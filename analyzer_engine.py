import requests
from bs4 import BeautifulSoup
import os
from urllib.parse import urljoin, urlparse, parse_qs
import yt_dlp
import google.generativeai as genai
import configparser
import logging
from pathlib import Path
import time
import json
from typing import List, Dict, Optional, Any
from dataclasses import dataclass
import hashlib
from datetime import datetime, timedelta
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import base64
from io import BytesIO
from collections import Counter
from konlpy.tag import Okt  # 한국어 형태소 분석기

# 로깅 설정
logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('news_analyzer.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class ArticleData:
    """기사 데이터 구조"""
    url: str
    title: str
    main_text: str
    image_paths: List[str] = None
    video_paths: List[str] = None
    ocr_texts: Dict[str, str] = None
    whisper_texts: Dict[str, str] = None
    gemini_summary: str = ""
    source_url: str = ""
    scraped_at: str = ""
    
    def __post_init__(self):
        if self.image_paths is None:
            self.image_paths = []
        if self.video_paths is None:
            self.video_paths = []
        if self.ocr_texts is None:
            self.ocr_texts = {}
        if self.whisper_texts is None:
            self.whisper_texts = {}
        if not self.scraped_at:
            self.scraped_at = datetime.now().isoformat()


class ScraperStrategy:
    """스크레이퍼 전략 인터페이스"""
    def __init__(self):
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        self.session = requests.Session()
        self.session.headers.update(self.headers)
        
        # 다운로드 폴더 생성
        Path("downloads").mkdir(exist_ok=True)
    
    def get_article_list(self, max_articles: int = 10) -> List[Dict[str, str]]:
        """기사 목록 가져오기"""
        raise NotImplementedError("get_article_list 메서드를 구현해야 합니다")
    
    def scrape_article_content(self, url: str,thumbnail_url: str = None, enable_whisper: bool = True) -> ArticleData:
        """KBS 기사 내용 스크레이핑 - API 기반"""
        logger.info(f"KBS 기사 본문 스크레이핑 시작: {url}")

        # ⭐ 이 줄 추가 (동영상 다운로드 여부를 인스턴스 변수로 저장)
        self._enable_whisper = enable_whisper

        # ⭐ 썸네일 다운로드 먼저 수행
        thumbnail_paths = []
        if thumbnail_url:
            logger.info(f"썸네일 다운로드 시도: {thumbnail_url}")
            try:
                full_url = thumbnail_url if thumbnail_url.startswith('http') else f"https://news.kbs.co.kr{thumbnail_url}"
                
                response = self.session.get(full_url, stream=True, timeout=15)
                if response.status_code == 200:
                    content_type = response.headers.get('content-type', '')
                    ext = self._get_file_extension(full_url, content_type, 'image')
                    filename = self._generate_filename('thumbnail', 0, ext)
                    
                    with open(filename, 'wb') as f:
                        f.write(response.content)
                    
                    if os.path.getsize(filename) > 1024:
                        thumbnail_paths.append(filename)
                        logger.info(f"✅ 썸네일 다운로드 성공: {filename}")
                    else:
                        os.remove(filename)
            except Exception as e:
                logger.error(f"썸네일 다운로드 실패: {e}")
        
        try:
            # URL에서 뉴스 코드 추출 (ncd 파라미터)
            import re
            from urllib.parse import urlparse, parse_qs
            
            parsed_url = urlparse(url)
            query_params = parse_qs(parsed_url.query)
            
            if 'ncd' in query_params:
                news_code = query_params['ncd'][0]
            else:
                # URL 패턴에서 코드 추출 시도
                ncd_match = re.search(r'ncd=([^&]+)', url)
                if ncd_match:
                    news_code = ncd_match.group(1)
                else:
                    logger.error(f"URL에서 뉴스 코드를 추출할 수 없음: {url}")
                    return ArticleData(
                        url=url,
                        title="뉴스 코드 추출 실패",
                        main_text="URL에서 뉴스 코드를 찾을 수 없습니다.",
                        source_url=url
                    )
            
            logger.info(f"뉴스 코드 추출: {news_code}")

            self.downloaded_video_urls.clear()
            
            # KBS getNewsInfo API 호출
            api_url = "https://news.kbs.co.kr/api/getNewsInfo"
            
            # API 파라미터 (실제 KBS에서 사용하는 구조)
            params = {
                'newsCode': news_code
            }
            
            # 헤더 설정
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
                'Accept': 'application/json, text/javascript, */*; q=0.01',
                'Accept-Language': 'ko-KR,ko;q=0.9,en;q=0.8',
                'Referer': url,  # 실제 기사 페이지를 리퍼러로
                'X-Requested-With': 'XMLHttpRequest',
                'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8'
            }
            
            logger.info(f"API 호출: {api_url}")
            logger.info(f"파라미터: {params}")
            
            # POST 방식으로 호출 (common.js에서 확인된 방식)
            response = self.session.post(
                api_url,
                data=params,
                headers=headers,
                timeout=20
            )
            
            logger.info(f"API 응답: {response.status_code}, 크기: {len(response.text)} bytes")
            
            if response.status_code == 200:
                try:
                    data = response.json()
                    logger.info(f"JSON 파싱 성공: success={data.get('success')}")
                    
                    if data.get('success'):
                        news_data = data.get('data', {})
                        
                        # ✅ list 처리 추가
                        if isinstance(news_data, list):
                            news_data = news_data[0] if news_data else {}
                        
                        
                        
                        if isinstance(news_data, dict):
                            # API에서 받은 데이터로 ArticleData 생성
                            title = news_data.get('newsTitle', '제목 없음')
                            main_text = news_data.get('newsContents', '')
                            
                            
                            import re
                            if main_text:
                                from bs4 import BeautifulSoup
                                soup = BeautifulSoup(main_text, 'html.parser')
                                main_text = soup.get_text(separator=' ', strip=True)
                                main_text = ' '.join(main_text.split())  # 공백 정리만

                            if not main_text:
                                main_text = news_data.get('summaryContents', '본문 내용 없음')
                                #main_text = self._remove_contact_info(main_text)
                            
                            logger.info(f"API 본문 길이: {len(main_text)} 문자")
                            
                            # 이미지 정보 추출
                            image_paths = []
                            if 'images' in news_data and isinstance(news_data['images'], list):
                                image_paths = self._download_api_images(news_data['images'], url)
                            
                            video_paths = []
                            # ⭐ enable_whisper가 True일 때만 동영상 다운로드
                            if hasattr(self, '_enable_whisper') and self._enable_whisper:
                                if 'vods' in news_data and news_data['vods']:
                                    video_paths = self._download_videos_via_hls_api(news_data['vods'], url)
                            
                            return ArticleData(
                                url=url,
                                title=title,
                                main_text=main_text,
                                image_paths=image_paths,
                                video_paths=video_paths,
                                source_url=url
                            )
                        else:
                            logger.warning(f"예상과 다른 데이터 구조: {type(news_data)}")
                    else:
                        logger.warning(f"API 오류 응답: {data.get('message', '알 수 없는 오류')}")
                        
                except json.JSONDecodeError as e:
                    logger.error(f"JSON 파싱 실패: {e}")
                    logger.info(f"응답 내용: {response.text[:500]}")
            else:
                logger.error(f"HTTP 오류: {response.status_code}")
                
        except requests.RequestException as e:
            logger.error(f"네트워크 오류: {e}")
        except Exception as e:
            logger.error(f"예상치 못한 오류: {e}")
            import traceback
            traceback.print_exc()
        
        # API 실패시 HTML 스크래핑 대안 (250번째 줄 근처)
        logger.info("API 실패, HTML 스크래핑으로 대체")
        fallback_result = self._fallback_html_scraping(url)

        # ⭐ 썸네일 경로를 폴백 결과에 추가
        if thumbnail_paths:
            fallback_result.image_paths = thumbnail_paths + fallback_result.image_paths

        return fallback_result


    def _download_api_images(self, images_data: list, base_url: str) -> List[str]:
        """API로 받은 이미지 정보로 다운로드 - 비디오 필터링 추가"""
        paths = []
        
        for i, img_info in enumerate(images_data[:5]):
            try:
                if isinstance(img_info, dict):
                    img_url = img_info.get('imgUrl') or img_info.get('orgImgUrl')
                    if img_url and not img_url.startswith('data:'):
                        full_url = img_url if img_url.startswith('http') else f"https://news.kbs.co.kr{img_url}"
                        
                        # HEAD 요청으로 Content-Type 먼저 확인
                        head_response = self.session.head(full_url, timeout=10)
                        content_type = head_response.headers.get('content-type', '').lower()
                        
                        # 비디오 파일이면 건너뛰기
                        if 'video' in content_type or 'octet-stream' in content_type:
                            logger.warning(f"비디오 파일 건너뛰기: {full_url}")
                            continue
                        
                        # 이미지가 아니면 건너뛰기
                        if not content_type.startswith('image/'):
                            logger.warning(f"이미지가 아닌 파일 건너뛰기: {content_type}")
                            continue
                        
                        response = self.session.get(full_url, stream=True, timeout=15)
                        if response.status_code == 200:
                            ext = self._get_file_extension(full_url, content_type, 'image')
                            filename = self._generate_filename('image', i, ext)
                            
                            with open(filename, 'wb') as f:
                                for chunk in response.iter_content(chunk_size=8192):
                                    if chunk:
                                        f.write(chunk)
                            
                            if os.path.getsize(filename) > 1000:
                                paths.append(filename)
                                logger.info(f"이미지 다운로드: {filename}")
                            else:
                                os.remove(filename)
                                
            except Exception as e:
                logger.error(f"이미지 다운로드 실패: {e}")
                
        return paths


    def _get_signed_video_url_from_api(self, relative_vod_url: str, referer_url: str) -> Optional[str]:
        """
        [2차 가공] getHlsNewsVodUrl API를 호출하여 서명된 최종 스트리밍 URL을 받아옵니다.
        """
        hls_api_url = "https://news.kbs.co.kr/api/getHlsNewsVodUrl"
        payload = {'vodUrl': relative_vod_url}
        headers = {
            'User-Agent': self.headers['User-Agent'],
            'Referer': referer_url,
            'X-Requested-With': 'XMLHttpRequest',
            'Content-Type': 'application/x-www-form-urlencoded; charset=UTF-8',
        }
        
        try:
            logger.info(f"HLS API 호출: {hls_api_url} (vodUrl: {relative_vod_url})")
            response = self.session.post(hls_api_url, data=payload, headers=headers, timeout=15)
            response.raise_for_status()
            
            data = response.json()
            if data.get('success') and data.get('data', {}).get('streamUrl'):
                signed_url = data['data']['streamUrl']
                logger.info(f"✅ 서명된 URL 획득 성공: {signed_url[:100]}...")
                return signed_url
            else:
                logger.error(f"HLS API 응답 오류: {data.get('message')}")
                return None
        except Exception as e:
            logger.error(f"HLS API 호출 실패: {e}", exc_info=True)
            return None

    def _download_videos_via_hls_api(self, vods_data: list, article_url: str) -> List[str]:
        """
        [최종 전략] vods 데이터를 기반으로 HLS API를 호출하여 동영상을 다운로드합니다.
        """
        paths = []
        for i, vod_info in enumerate(vods_data[:3]):
            try:
                relative_vod_url = vod_info.get('vodUrl')
                if not relative_vod_url:
                    continue
                
                # 2단계: 서명된 URL 가져오기
                signed_url = self._get_signed_video_url_from_api(relative_vod_url, article_url)
                if not signed_url or self._is_video_duplicate(signed_url):
                    continue
                    
                # 3단계: 다운로드
                filename = self._generate_filename('video', i, 'mp4')
                ydl_opts = {'format': 'best[height<=720]/best', 'outtmpl': filename, 'quiet': True}
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    ydl.download([signed_url])
                
                if os.path.exists(filename) and os.path.getsize(filename) > 10240:
                    paths.append(filename)
                    logger.info(f"✅ 동영상 다운로드 성공: {filename}")
                elif os.path.exists(filename):
                    os.remove(filename)

            except Exception as e:
                logger.error(f"동영상 처리 중 오류: {e}", exc_info=True)
        return paths

    def _fallback_html_scraping(self, url: str) -> ArticleData:
        """API 실패시 HTML 스크래핑 대안"""
        logger.info("HTML 스크래핑 방식으로 기사 내용 추출 시도")
        
        try:
            response = self.session.get(url, timeout=20)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 제목 추출
            title = self._extract_article_title(soup)
            
            # 본문 추출
            main_text = self._extract_article_content(soup)
            
            # 미디어 파일 다운로드
            image_paths = self._download_images(soup, url)
            video_paths = self._download_videos(soup)
            
            return ArticleData(
                url=url,
                title=title,
                main_text=main_text,
                image_paths=image_paths,
                video_paths=video_paths,
                source_url=url
            )
            
        except Exception as e:
            logger.error(f"HTML 스크래핑 실패: {e}")
            return ArticleData(
                url=url,
                title="스크래핑 실패",
                main_text=f"기사 내용을 가져올 수 없습니다: {e}",
                source_url=url
            )
    
    def _is_valid_url(self, url: str) -> bool:
        """URL 유효성 검사"""
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except:
            return False
    
    def _clean_text(self, text: str) -> str:
        """텍스트 정리"""
        if not text:
            return ""
        
        # 연속된 공백과 줄바꿈 정리
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return '\n'.join(lines)
    
    def _generate_filename(self, media_type: str, index: int, ext: str) -> str:
        """고유 파일명 생성"""
        timestamp = int(time.time() * 1000)  # 밀리초 단위로 더 세밀하게
        return f"downloads/{media_type}_{timestamp}_{index}.{ext}"

    # ⭐ 여기에 추가하세요 ⭐
    def _get_file_extension(self, url: str, content_type: str, media_type: str) -> str:
        """파일 확장자 결정"""
        # Content-Type에서 확장자 매핑
        type_map = {
            'image/jpeg': 'jpg',
            'image/jpg': 'jpg', 
            'image/png': 'png',
            'image/gif': 'gif',
            'image/webp': 'webp',
            'image/bmp': 'bmp',
            'image/svg+xml': 'svg'
        }
        
        # 1. Content-Type 우선
        if content_type in type_map:
            return type_map[content_type]
        
        # 2. URL에서 확장자 추출
        from urllib.parse import urlparse
        parsed_url = urlparse(url)
        if parsed_url.path:
            path_parts = parsed_url.path.split('.')
            if len(path_parts) > 1:
                ext = path_parts[-1].lower()
                valid_exts = ['jpg', 'jpeg', 'png', 'gif', 'webp', 'bmp', 'svg', 'mp4', 'avi', 'mov']
                if ext in valid_exts and len(ext) <= 4:
                    return 'jpg' if ext == 'jpeg' else ext
        
        # 3. 기본값
        return 'jpg' if media_type == 'image' else 'mp4'
    
    # _remove_contact_info 메서드 전체를 이걸로 교체하세요.

    def _remove_contact_info(self, text: str) -> str:
        """제보 정보 및 개인정보 제거 - 강화 버전"""
        if not text:
            return ""
        
        import re
        
        # 1. '■ 제보하기' 또는 '[사진 출처'가 보이면, 그 지점부터 글 끝까지 모두 삭제
        #    이것이 가장 확실하고 강력한 방법입니다.
        cutoff_patterns = ['■ 제보하기', '[사진 출처']
        for pattern in cutoff_patterns:
            if pattern in text:
                text = text.split(pattern)[0]
        
        # 2. 혹시라도 남아있을 수 있는 개별 정보들을 추가로 제거
        individual_patterns = [
            r'KBS제보.*?채널\s*추가',
            r'유튜브.*?구독해주세요!?',
            r'\d{2,4}[-\s]?\d{3,4}[-\s]?\d{4}',  # 전화번호
            r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}',  # 이메일
        ]
        for pattern in individual_patterns:
            text = re.sub(pattern, '', text, flags=re.IGNORECASE)
        
        # 3. 마지막으로 텍스트 정리
        text = re.sub(r'\n\s*\n+', '\n\n', text)  # 연속 빈 줄 제거
        return text.strip()
class KbsScraper(ScraperStrategy):
    """KBS 뉴스 스크레이퍼"""
    
    def __init__(self):
        super().__init__()
        self.base_urls = {
            'main': 'https://news.kbs.co.kr/news/pc/main.do',
            'politics': 'https://news.kbs.co.kr/news/pc/list.do?SEARCH_LGE_CD=0001',
            'economy': 'https://news.kbs.co.kr/news/pc/list.do?SEARCH_LGE_CD=0002',
            'society': 'https://news.kbs.co.kr/news/pc/list.do?SEARCH_LGE_CD=0003'
        }
        # 세션 지속성을 위한 설정
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
        
        # 연결 풀 설정 (재사용으로 더 자연스럽게)
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        
        retry_strategy = Retry(
            total=3,
            backoff_factor=2,  # 재시도 간격 증가
            status_forcelist=[429, 500, 502, 503, 504],
        )
        
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)

        self.downloaded_video_urls = set()  # 중복 동영상 방지용

    
    def get_article_list(self, max_articles: int = 10, category: str = 'main') -> List[Dict[str, str]]:
        """KBS 뉴스 목록 수집 - 실제 API 구조 기반"""
        
        logger.info(f"KBS API 방식으로 뉴스 목록 수집 시작 (카테고리: {category})")
        
        # 실제 확인된 KBS API 엔드포인트들
        api_endpoints = [
            "https://news.kbs.co.kr/api/getFlashList",  # 속보 뉴스 (실제 확인됨)
            "https://news.kbs.co.kr/api/getNewsList",   # 일반 뉴스 목록 (추정)
            "https://news.kbs.co.kr/api/getMainNewsList"  # 메인 뉴스 (추정)
        ]
        
        # 실제 확인된 파라미터 구조 반영
        base_params = {
            'directYn': 'Y',
            'expMainYn': 'Y', 
            'delYn': 'N'
        }
        
        # 카테고리별 추가 파라미터 (실제 네트워크 분석 결과 반영 필요)
        if category != 'main':
            category_codes = {
                'politics': '0001',
                'economy': '0002', 
                'society': '0003',
                'international': '0004'
            }
            base_params['SEARCH_LGE_CD'] = category_codes.get(category, '0001')
        
        # 실제 KBS 사이트와 동일한 헤더 설정
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/json, text/javascript, */*; q=0.01',
            'Accept-Language': 'ko-KR,ko;q=0.9,en;q=0.8',
            'Referer': 'https://news.kbs.co.kr/news/mobile/program/program.do?bcd=0001',
            'X-Requested-With': 'XMLHttpRequest'
        }
        
        # 여러 API 엔드포인트 시도
        for api_url in api_endpoints:
            try:
                logger.info(f"API 호출 시도: {api_url}")
                
                response = self.session.get(
                    api_url,
                    params=base_params,
                    headers=headers,
                    timeout=15
                )
                
                logger.info(f"API 응답: {response.status_code}, 크기: {len(response.text)} bytes")
                
                if response.status_code == 200:
                    try:
                        data = response.json()
                        
                        # 실제 응답 구조에 따른 파싱 (첫 번째 문서 기준)
                        if isinstance(data, list) and len(data) > 0:
                            # 직접 배열 형태 (속보 뉴스 형태)
                            articles = self._parse_flash_news(data, max_articles)
                            if articles:
                                logger.info(f"✅ 속보 뉴스 API 성공: {len(articles)}개")
                                return articles
                        
                        elif isinstance(data, dict):
                            # KBS API 표준 응답 구조 {'success': true, 'message': '...', 'data': [...]}
                            logger.info(f"API 응답 상세: success={data.get('success')}, message='{data.get('message')}'")
                            
                            if data.get('success') and 'data' in data:
                                api_data = data['data']
                                logger.info(f"data 키 타입: {type(api_data)}, 길이: {len(api_data) if isinstance(api_data, (list, str)) else 'N/A'}")
                                
                                # data가 리스트인 경우 (뉴스 목록)
                                if isinstance(api_data, list) and len(api_data) > 0:
                                    logger.info(f"첫 번째 아이템 키들: {list(api_data[0].keys()) if isinstance(api_data[0], dict) else api_data[0]}")
                                    articles = self._parse_regular_news(api_data, max_articles)
                                    if articles:
                                        logger.info(f"✅ 일반 뉴스 API 성공: {len(articles)}개")
                                        return articles
                                
                                # data가 문자열인 경우 (날짜 등)
                                elif isinstance(api_data, str):
                                    logger.info(f"data가 문자열: {api_data}")
                            
                            else:
                                logger.warning(f"API 응답 실패: {data.get('message', '알 수 없는 오류')}")
                        
                        logger.info(f"파싱할 수 있는 뉴스 데이터 없음: {type(data)}")
                        
                    except json.JSONDecodeError as e:
                        logger.warning(f"JSON 파싱 실패: {e}")
                        continue
                else:
                    logger.warning(f"HTTP 오류: {response.status_code}")
                    
            except requests.RequestException as e:
                logger.warning(f"네트워크 오류 ({api_url}): {e}")
                continue
            except Exception as e:
                logger.warning(f"예상치 못한 오류 ({api_url}): {e}")
                continue
        
        # 모든 API 시도 실패시 대안 방식
        logger.info("모든 API 호출 실패, 대안 방식으로 전환")
        return self._fallback_scraping(max_articles, category)


    def _parse_flash_news(self, data: list, max_articles: int) -> List[Dict[str, str]]:
        """속보 뉴스 형태 파싱 (실제 확인된 구조)"""
        articles = []
        
        for item in data[:max_articles]:
            if not isinstance(item, dict):
                continue
            
            # 실제 확인된 키 이름들 사용
            title = item.get('flashEditContents', '').strip()
            url = item.get('url', '')
            
            # 제목에서 <속보> 태그 정리
            if title:
                title = title.replace('<속보>', '').strip()
                if title.startswith('>'):
                    title = title[1:].strip()
            
            if title and url and len(title) > 5:
                articles.append({
                    'url': url,
                    'title': title[:150],
                    'source_url': 'flash_api'
                })
                logger.info(f"속보 뉴스: {title[:50]}...")
        
        return articles


    def _parse_regular_news(self, data: list, max_articles: int) -> List[Dict[str, str]]:
        """일반 뉴스 형태 파싱 - KBS API 실제 구조 반영"""
        articles = []
        
        for item in data[:max_articles]:
            if not isinstance(item, dict):
                continue
            
            title = item.get('newsTitle', '').strip()
            news_code = item.get('newsCode', '')
            
            # ⭐ 썸네일 이미지 URL 추출
            thumbnail_url = item.get('imgUrl') or item.get('orgImgUrl')
            
            if title and news_code and len(title) > 5:
                url = f"https://news.kbs.co.kr/news/view.do?ncd={news_code}"
                
                import re
                title = re.sub(r'<[^>]+>', '', title)
                title = title.strip()
                
                # ⭐⭐⭐ 여기가 핵심: article_info 딕셔너리 생성 ⭐⭐⭐
                article_info = {
                    'url': url,
                    'title': title[:150],
                    'source_url': 'kbs_api'
                }
                
                # ⭐⭐⭐ 썸네일 URL이 있으면 추가 ⭐⭐⭐
                if thumbnail_url:
                    article_info['thumbnail_url'] = thumbnail_url
                
                articles.append(article_info)
                logger.info(f"KBS API 뉴스: {title[:50]}...")
        
        logger.info(f"총 {len(articles)}개 뉴스 파싱 완료")
        return articles


    def _fallback_scraping(self, max_articles: int, category: str) -> List[Dict[str, str]]:
        """API 실패시 대안 스크래핑 방식"""
        logger.info("대안 스크래핑 방식 시작...")
        
        # RSS 피드 시도
        try:
            rss_urls = [
                'https://world.kbs.co.kr/service/news_rss.htm?lang=k',
                'https://news.kbs.co.kr/rss/news.rss'
            ]
            
            for rss_url in rss_urls:
                try:
                    logger.info(f"RSS 피드 시도: {rss_url}")
                    response = self.session.get(rss_url, timeout=10)
                    
                    if response.status_code == 200:
                        from xml.etree import ElementTree as ET
                        root = ET.fromstring(response.text)
                        
                        articles = []
                        for item in root.findall('.//item')[:max_articles]:
                            title_elem = item.find('title')
                            link_elem = item.find('link')
                            
                            if title_elem is not None and link_elem is not None:
                                title = title_elem.text
                                link = link_elem.text
                                
                                if title and link and len(title) > 10:
                                    articles.append({
                                        'url': link,
                                        'title': title[:150],
                                        'source_url': f'rss_feed_{rss_url}'
                                    })
                        
                        if articles:
                            logger.info(f"RSS 피드 성공: {len(articles)}개 기사")
                            return articles
                            
                except Exception as e:
                    logger.warning(f"RSS 피드 실패 ({rss_url}): {e}")
                    continue
        
        except Exception as e:
            logger.error(f"RSS 피드 처리 중 오류: {e}")
        
        # 최후 수단: 간단한 HTML 스크래핑
        logger.info("최후 수단으로 HTML 스크래핑 시도...")
        return self._simple_html_scraping(max_articles, category)


    def _simple_html_scraping(self, max_articles: int, category: str) -> List[Dict[str, str]]:
        """간단한 HTML 스크래핑 (최후 수단)"""
        test_urls = [
            'https://news.kbs.co.kr/',
            'https://news.kbs.co.kr/news/list.do?icd=19588',  # 정치
            'https://news.kbs.co.kr/news/list.do?icd=19589',  # 경제
        ]
        
        for url in test_urls:
            try:
                logger.info(f"HTML 스크래핑 시도: {url}")
                response = self.session.get(url, timeout=15)
                
                if response.status_code != 200:
                    continue
                    
                soup = BeautifulSoup(response.text, 'html.parser')
                articles = []
                
                # 다양한 링크 패턴 시도
                link_patterns = [
                    'a[href*="view.do"]',
                    'a[href*="/news/"]',
                    'a[href*="ncd="]'
                ]
                
                for pattern in link_patterns:
                    links = soup.select(pattern)
                    
                    for link in links[:max_articles]:
                        href = link.get('href', '')
                        title = link.get_text(strip=True)
                        
                        if not title or len(title) < 10:
                            continue
                        
                        if href.startswith('/'):
                            full_url = 'https://news.kbs.co.kr' + href
                        else:
                            full_url = href
                        
                        if 'kbs.co.kr' in full_url:
                            articles.append({
                                'url': full_url,
                                'title': title[:150],
                                'source_url': url
                            })
                    
                    if articles:
                        logger.info(f"HTML 스크래핑 성공: {len(articles)}개 기사")
                        return articles[:max_articles]
            
            except Exception as e:
                logger.warning(f"HTML 스크래핑 실패 ({url}): {e}")
                continue
        
        logger.warning("모든 방법 실패")
        return []


    def search_articles(self,
                        query: str = None,
                        start_date: str = None,
                        end_date: str = None,
                        max_articles: int = 20) -> List[Dict[str, str]]:
        """KBS 추천 검색 API - 날짜 필터 개선 버전"""
        
        # ⭐ 날짜 자동 설정: 미지정 시 최근 1개월
        from datetime import datetime, timedelta
        
        if not start_date:
            one_month_ago = datetime.now() - timedelta(days=30)
            start_date = one_month_ago.strftime("%Y%m%d")
            logger.info(f"시작 날짜 자동 설정: {start_date} (최근 1개월)")
        
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")
            logger.info(f"종료 날짜 자동 설정: {end_date} (오늘)")
        
        logger.info(f"KBS 검색 - 키워드: '{query}', 기간: {start_date}~{end_date}")
        
        api_url = "https://reco.kbs.co.kr/v2/search"
        
        params = {
            'target': 'newstotal',
            'keyword': query if query else '',
            'page': 1,
            'page_size': max_articles,
            'sort_option': 'date',
            'searchfield': 'all'
        }
        
        # ⭐ 날짜 형식 변환 (YYYYMMDD → YYYY.MM.DD)
        params['sdate'] = f"{start_date[:4]}.{start_date[4:6]}.{start_date[6:]}"
        params['edate'] = f"{end_date[:4]}.{end_date[4:6]}.{end_date[6:]}"
        
        logger.info(f"API 파라미터: {params}")
        
        try:
            response = self.session.get(api_url, params=params, timeout=20)
            response.raise_for_status()
            
            data = response.json()
            
            if data.get('status') == 200 and 'data' in data:
                search_results = data['data']
                logger.info(f"✅ {len(search_results)}개 기사 발견")
                
                seen_urls = set()
                articles = []
                
                for item in search_results:
                    url = item.get('target_url')
                    
                    if not url or url in seen_urls:
                        continue
                    seen_urls.add(url)
                    
                    articles.append({
                        'url': url,
                        'title': item.get('title'),
                        'thumbnail_url': item.get('image_w'),
                        'source_url': 'reco_api'
                    })
                
                return articles
            else:
                logger.error(f"API 오류: {data.get('reason')}")
                return []
        
        except Exception as e:
            logger.error(f"검색 실패: {e}")
            return []

    def debug_kbs_api(self):
        """KBS API 구조 디버깅 (개발자 도구 Network 탭 참조용)"""
        logger.info("=== KBS API 구조 디버깅 ===")
        logger.info("다음 단계로 진행하세요:")
        logger.info("1. Chrome에서 https://news.kbs.co.kr/ 접속")
        logger.info("2. F12 키로 개발자 도구 열기")  
        logger.info("3. Network 탭 클릭")
        logger.info("4. 페이지 새로고침 (F5)")
        logger.info("5. 'getNewsList' 또는 'news' 관련 요청 찾기")
        logger.info("6. 해당 요청의 URL, 파라미터, 응답 구조 확인")
        logger.info("7. 이 정보를 바탕으로 위 코드의 파라미터와 파싱 로직 수정")
        
        # 테스트 API 호출
        api_url = "https://news.kbs.co.kr/api/getFlashList"
        test_params = {
            'directYn': 'Y',
            'expMainYn': 'Y',
            'delYn': 'N'
        }
        
        try:
            response = self.session.get(api_url, params=test_params, timeout=10)
            logger.info(f"테스트 API 호출 결과: {response.status_code}")
            logger.info(f"응답 헤더: {dict(response.headers)}")
            logger.info(f"응답 내용 (처음 1000자): {response.text[:1000]}")
        except Exception as e:
            logger.info(f"테스트 API 호출 실패: {e}")

    def debug_kbs_page(self, url: str = None):
        """KBS 페이지 구조 상세 디버깅"""
        if not url:
            url = "https://news.kbs.co.kr/news/pc/main.do"
        
        logger.info(f"=== KBS 페이지 구조 디버깅: {url} ===")
        
        try:
            response = self.session.get(url, timeout=20)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 1. 기본 정보
            logger.info(f"응답 코드: {response.status_code}")
            logger.info(f"페이지 제목: {soup.find('title').get_text() if soup.find('title') else 'None'}")
            
            # 2. 모든 링크 분석
            all_links = soup.find_all('a', href=True)
            logger.info(f"전체 링크 수: {len(all_links)}")
            
            # 3. view.do 패턴 분석
            view_links = [l for l in all_links if 'view.do' in l.get('href', '')]
            logger.info(f"view.do 포함 링크: {len(view_links)}개")
            
            for i, link in enumerate(view_links[:5]):  # 처음 5개만
                logger.info(f"  view.do 링크 {i+1}: {link.get('href')}")
                logger.info(f"    텍스트: {link.get_text(strip=True)[:50]}...")
                logger.info(f"    클래스: {link.get('class', [])}")
            
            # 4. 주요 컨테이너 분석
            containers = soup.find_all(['div', 'section', 'article'], class_=True)
            news_containers = [c for c in containers 
                            if any(word in ' '.join(c.get('class', [])).lower() 
                                    for word in ['news', 'article', 'story', 'headline', 'main'])]
            
            logger.info(f"뉴스 관련 컨테이너: {len(news_containers)}개")
            for i, container in enumerate(news_containers[:3]):
                logger.info(f"  컨테이너 {i+1}: {container.name}, 클래스: {container.get('class')}")
                inner_links = container.find_all('a', href=True)
                logger.info(f"    내부 링크 수: {len(inner_links)}")
            
        except Exception as e:
            logger.error(f"디버깅 실패: {e}")
    

    def debug_search_page(self, query: str):
        """검색 페이지 구조 분석"""
        search_url = f"https://news.kbs.co.kr/news/pc/search/search.do?query={query}"
        
        try:
            response = self.session.get(search_url, timeout=15)
            logger.info(f"검색 URL: {search_url}")
            logger.info(f"응답 코드: {response.status_code}")
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # 페이지 제목
                logger.info(f"페이지 제목: {soup.find('title').get_text() if soup.find('title') else 'None'}")
                
                # 모든 링크 출력
                all_links = soup.find_all('a', href=True)
                logger.info(f"전체 링크 수: {len(all_links)}")
                
                # view.do 포함 링크
                view_links = [l for l in all_links if 'view.do' in l.get('href', '')]
                logger.info(f"view.do 링크 수: {len(view_links)}")
                
                for i, link in enumerate(view_links[:5]):
                    logger.info(f"  링크 {i+1}: {link.get('href')}")
                    logger.info(f"    제목: {link.get_text(strip=True)[:50]}")
        
        except Exception as e:
            logger.error(f"디버깅 실패: {e}")


    def _extract_title_from_link(self, link) -> str:
        """링크에서 제목 추출"""
        # 다양한 방법으로 제목 추출 시도
        title_selectors = [
            'p.title',           # KBS 메인 페이지
            '.news-title',       # 뉴스 제목 클래스
            '.title',           # 일반 제목 클래스
            'h3', 'h4', 'h5'    # 헤딩 태그들
        ]
        
        for selector in title_selectors:
            title_elem = link.select_one(selector)
            if title_elem:
                title = title_elem.get_text(strip=True)
                if title and len(title) > 5:
                    return title
        
        # 링크 텍스트 자체를 제목으로 사용
        title = link.get_text(strip=True)
    
    
        
        

    def _clean_text(self, text: str) -> str:
        """텍스트 정리"""
        if not text:
            return ""
        
        # 여러 줄바꿈을 하나로
        import re
        text = re.sub(r'\n\s*\n', '\n\n', text)
        
        # 앞뒤 공백 제거
        text = text.strip()
        
        return text
    

    


    def _download_images(self, soup, base_url: str) -> List[str]:
        """이미지 다운로드"""
        image_selectors = [
            '#cont_newstext img',
            '.news-content img',
            '.article-body img'
        ]
        
        all_images = []
        for selector in image_selectors:
            all_images.extend(soup.select(selector))
        
        return self._download_media(all_images, 'src', base_url, 'image')
    

    def _is_video_duplicate(self, video_url: str) -> bool:
        """동영상 URL 중복 체크 및 기록"""
        import hashlib
        url_hash = hashlib.md5(video_url.encode()).hexdigest()
        
        if url_hash in self.downloaded_video_urls:
            logger.info(f"중복 동영상 건너뛰기: {video_url[:50]}...")
            return True
        
        self.downloaded_video_urls.add(url_hash)
        return False



    def _download_videos(self, soup) -> List[str]:
        """동영상 다운로드 - 균형잡힌 접근"""
        paths = []
        
        # 1. HTML5 video 태그 (KBS 자체 호스팅)
        video_tags = soup.select('video source[src], video[src]')
        for i, tag in enumerate(video_tags):
            if len(paths) >= 3:
                break
            
            src = tag.get('src') or (tag.parent.get('src') if tag.parent else None)
            
            # 동영상 파일인지 확인 (확장자 체크)
            if src and src.startswith('http'):
                if self._is_video_duplicate(src):
                    continue

                video_extensions = ['.mp4', '.webm', '.ogg', '.avi', '.mov', '.flv', '.mkv']
                if any(ext in src.lower() for ext in video_extensions):
                    try:
                        logger.info(f"직접 동영상 다운로드 시도: {src[:100]}...")
                        filename = self._generate_filename('video', len(paths), 'mp4')
                        
                        # yt-dlp 사용 (Gemini가 맞음 - 직접 링크도 처리 가능)
                        ydl_opts = {
                            'format': 'best',
                            'outtmpl': filename,
                            'quiet': True,
                            'no_warnings': True
                        }
                        
                        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                            ydl.download([src])
                        
                        if os.path.exists(filename) and os.path.getsize(filename) > 1024:
                            paths.append(filename)
                            logger.info(f"동영상 다운로드 완료: {filename}")
                            
                    except Exception as e:
                        logger.error(f"동영상 다운로드 실패: {src[:50]}..., {e}")
        
        # 2. iframe 임베드 (YouTube/Vimeo 등)
        iframe_tags = soup.select('iframe[src]')
        for i, tag in enumerate(iframe_tags):
            if len(paths) >= 3:
                break
            
            src = tag.get('src')
            if src and self._is_video_duplicate(src):
                continue
            
            # 동영상 플랫폼인지 확인
            video_platforms = ['youtube.com', 'youtu.be', 'vimeo.com', 'dailymotion.com']
            if src and any(platform in src for platform in video_platforms):
                try:
                    filename = self._generate_filename('video', len(paths), 'mp4')
                    
                    ydl_opts = {
                        'format': 'best[height<=480]/best',
                        'outtmpl': filename,
                        'quiet': True,
                        'no_warnings': True
                    }
                    
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([src])
                    
                    if os.path.exists(filename) and os.path.getsize(filename) > 1024:
                        paths.append(filename)
                        logger.info(f"임베드 동영상 다운로드 완료: {filename}")
                        
                except Exception as e:
                    logger.error(f"임베드 다운로드 실패: {src[:50]}..., {e}")
        
        return paths
    

    
    
    def _download_media(self, tags, attr: str, base_url: str, media_type: str) -> List[str]:
        """미디어 파일 다운로드 - 개선된 버전"""
        paths = []
        
        for i, tag in enumerate(tags):
            if len(paths) >= 5:  # 최대 5개 파일로 제한
                break
                
            media_url = tag.get(attr)
            if not media_url:
                continue
            
            # 데이터 URL이나 작은 이미지 건너뛰기
            if (media_url.startswith('data:') or 
                'pixel' in media_url.lower() or 
                'spacer' in media_url.lower()):
                continue
                
            full_media_url = urljoin(base_url, media_url)
            
            try:
                response = self.session.get(full_media_url, stream=True, timeout=15)
                response.raise_for_status()
                
                # 콘텐츠 타입 및 크기 확인
                content_type = response.headers.get('content-type', '').lower()
                content_length = int(response.headers.get('content-length', 0))
                
                if media_type == 'image':
                    if not content_type.startswith('image/'):
                        logger.warning(f"이미지가 아닌 콘텐츠: {content_type}")
                        continue
                    
                    if content_length > 0 and content_length < 1000:  # 1KB 미만 건너뛰기
                        logger.warning(f"파일이 너무 작음: {content_length} bytes")
                        continue
                
                # 파일 확장자 결정
                ext = self._get_file_extension(full_media_url, content_type, media_type)
                filename = self._generate_filename(media_type, i, ext)
                
                # 파일 다운로드
                with open(filename, 'wb') as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                
                # 파일 크기 재확인
                file_size = os.path.getsize(filename)
                if file_size > 500:  # 500바이트보다 큰 파일만
                    paths.append(filename)
                    logger.info(f"다운로드 완료: {filename} ({file_size} bytes)")
                else:
                    os.remove(filename)
                    logger.warning(f"파일이 너무 작아서 삭제: {filename} ({file_size} bytes)")
                    
            except requests.RequestException as e:
                logger.error(f"미디어 다운로드 네트워크 오류: {full_media_url}, {e}")
            except Exception as e:
                logger.error(f"미디어 다운로드 실패: {full_media_url}, {e}")
                
        return paths
    
    def _download_youtube_videos(self, tags, attr: str) -> List[str]:
        """YouTube 동영상 다운로드 - 개선된 버전"""
        paths = []
        
        for i, tag in enumerate(tags):
            if len(paths) >= 3:  # 최대 3개 동영상으로 제한
                break
                
            video_url = tag.get(attr)
            if not video_url:
                continue
            
            # YouTube URL 정리
            if not ('youtube.com' in video_url or 'youtu.be' in video_url):
                continue
                
            try:
                filename = self._generate_filename('video', i, 'mp4')
                
                ydl_opts = {
                    'format': 'best[height<=480]/best',  # 480p 이하로 제한 (용량 절약)
                    'outtmpl': filename,
                    'quiet': True,
                    'no_warnings': True,
                    'extract_flat': False,
                    'writesubtitles': False,
                    'writeautomaticsub': False,
                }
                
                with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                    info = ydl.extract_info(video_url, download=True)
                    
                    if os.path.exists(filename):
                        file_size = os.path.getsize(filename)
                        if file_size > 1024:  # 1KB보다 큰 파일만
                            paths.append(filename)
                            logger.info(f"동영상 다운로드 완료: {filename} ({file_size} bytes)")
                        else:
                            os.remove(filename)
                            logger.warning(f"동영상 파일이 너무 작아서 삭제: {filename}")
                        
            except Exception as e:
                logger.error(f"YouTube 다운로드 실패: {video_url}, {e}")
                
        return paths
    
    


# 다른 언론사 스크레이퍼들도 여기에 추가 가능
class NaverNewsScraper(ScraperStrategy):
    """네이버 뉴스 스크레이퍼 (예시)"""
    pass

class YonhapScraper(ScraperStrategy):
    """연합뉴스 스크레이퍼 (예시)"""
    pass

class SbsScraper(ScraperStrategy):
    """SBS 뉴스 스크레이퍼"""
    
    def __init__(self):
        super().__init__()
        self.base_url = 'https://news.sbs.co.kr'
    
    def get_article_list(self, max_articles: int = 10) -> List[Dict[str, str]]:
        """SBS 메인 페이지에서 최신 뉴스 목록 수집"""
        logger.info(f"SBS 최신 뉴스 {max_articles}개 수집 시작")
        
        try:
            # SBS 메인 뉴스 페이지
            main_url = 'https://news.sbs.co.kr/news/newsMain.do'
            response = self.session.get(main_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # SBS 뉴스 링크 패턴 (endPage.do?news_id=...)
            news_links = soup.select('a[href*="endPage.do?news_id="]')
            
            articles = []
            seen_ids = set()  # 중복 제거용
            
            for link in news_links:
                if len(articles) >= max_articles:
                    break
                
                href = link.get('href', '')
                if not href:
                    continue
                
                # news_id 추출
                import re
                match = re.search(r'news_id=([^&]+)', href)
                if not match:
                    continue
                
                news_id = match.group(1)
                
                # 중복 체크
                if news_id in seen_ids:
                    continue
                seen_ids.add(news_id)
                
                # 전체 URL 생성
                full_url = href if href.startswith('http') else f'https://news.sbs.co.kr{href}'
                
                # 제목 추출
                title = link.get_text(strip=True)
                if not title or len(title) < 10:
                    continue
                
                articles.append({
                    'url': full_url,
                    'title': title[:150],
                    'news_id': news_id,
                    'source_url': 'sbs_main'
                })
                logger.info(f"SBS 뉴스: {title[:50]}...")
            
            logger.info(f"SBS 뉴스 {len(articles)}개 수집 완료")
            return articles
            
        except Exception as e:
            logger.error(f"SBS 뉴스 목록 수집 실패: {e}")
            return []
    
    def search_articles(self, query: str = None, start_date: str = None, 
                    end_date: str = None, max_articles: int = 20) -> List[Dict[str, str]]:
        """SBS 뉴스 검색 - 날짜 필터 지원"""
    
        if not query:
            logger.warning("검색어가 없습니다.")
            return []
        
        # ⭐ 날짜 자동 설정
        from datetime import datetime, timedelta
        
        if not start_date:
            start_date = (datetime.now() - timedelta(days=30)).strftime("%Y%m%d")
        if not end_date:
            end_date = datetime.now().strftime("%Y%m%d")
        
        logger.info(f"SBS 검색: '{query}', 기간: {start_date}~{end_date}")
        
        api_url = "https://searchapi.news.sbs.co.kr/search/news"
        
        params = {
            'query': query,
            'collection': 'news_sbs',
            'offset': 0,
            'limit': max_articles,
            'sort': 'date'  # ⭐ 최신순 정렬
        }
        
        # ⭐⭐⭐ 핵심 수정 ⭐⭐⭐
        if start_date:
            params['sdate'] = start_date  # startDate (X) → sdate (O)
        if end_date:
            params['edate'] = end_date    # endDate (X) → edate (O)
        
        headers = {
            'User-Agent': 'Mozilla/5.0',
            'Referer': 'https://news.sbs.co.kr/',
            'Origin': 'https://news.sbs.co.kr'
        }
        
        try:
            response = self.session.get(api_url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            
            logger.info(f"SBS API 요청 URL: {response.url}")  # ⭐ 디버깅용 로그 추가
            
            data = response.json()
            news_items = data.get('news_sbs', [])
            
            if not news_items:
                logger.info("SBS 검색 결과 없음")
                return []
            
            seen_ids = set()
            articles = []
            
            for item in news_items:
                news_id = item.get('DOCID')
                
                if not news_id or news_id in seen_ids:
                    continue
                seen_ids.add(news_id)
                
                title = item.get('TITLE', '').replace("<!HS>", "").replace("<!HE>", "")
                date = item.get('DATE', '')  # ⭐ 이미 YYYY.MM.DD 형식으로 제공됨
                
                articles.append({
                    'url': f"https://news.sbs.co.kr/news/endPage.do?news_id={news_id}",
                    'title': title,
                    'news_id': news_id,
                    'thumbnail_url': item.get('IMAGE', ''),
                    'source_url': 'sbs_api',
                    'date': date  # ⭐ 날짜 정보 추가
                })
            
            logger.info(f"SBS 검색 결과: {len(articles)}개")
            return articles
            
        except Exception as e:
            logger.error(f"SBS 검색 실패: {e}")
            return []
    
    def scrape_article_content(self, url: str, thumbnail_url: str = None, enable_whisper: bool = True) -> ArticleData:
        """SBS 기사 본문 스크래핑 - JSON-LD 기반"""
        logger.info(f"SBS 기사 스크래핑: {url}")

        # ⭐ 이 줄 추가
        self._enable_whisper = enable_whisper
        
        # 썸네일 다운로드
        thumbnail_paths = []
        if thumbnail_url:
            try:
                full_url = thumbnail_url if thumbnail_url.startswith('http') else f"https:{thumbnail_url}"
                response = self.session.get(full_url, stream=True, timeout=15)
                if response.status_code == 200:
                    content_type = response.headers.get('content-type', '')
                    ext = self._get_file_extension(full_url, content_type, 'image')
                    filename = self._generate_filename('thumbnail', 0, ext)
                    
                    with open(filename, 'wb') as f:
                        f.write(response.content)
                    
                    if os.path.getsize(filename) > 1024:
                        thumbnail_paths.append(filename)
                        logger.info(f"✅ SBS 썸네일 다운로드: {filename}")
                    else:
                        os.remove(filename)
            except Exception as e:
                logger.error(f"SBS 썸네일 다운로드 실패: {e}")
        
        try:
            # news_id 추출
            import re
            match = re.search(r'news_id=([^&]+)', url)
            if not match:
                logger.error("news_id를 찾을 수 없습니다")
                return ArticleData(url=url, title="오류", main_text="news_id 추출 실패", source_url=url)
            
            news_id = match.group(1)
            article_url = f"https://news.sbs.co.kr/news/endPage.do?news_id={news_id}"
            
            response = self.session.get(article_url, timeout=15)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # JSON-LD 데이터 파싱
            json_ld_scripts = soup.find_all('script', type='application/ld+json')
            data = None
            
            for script in json_ld_scripts:
                try:
                    import json
                    parsed = json.loads(script.string)
                    if parsed.get('@type') == 'NewsArticle':
                        data = parsed
                        break
                except:
                    continue
            
            if not data:
                logger.warning("JSON-LD 데이터 없음, HTML 파싱으로 대체")
                return self._fallback_html_scraping(url, thumbnail_paths)
            
            # 데이터 추출
            title = data.get('headline', '제목 없음')
            article_body = data.get('articleBody', '')
            
            # HTML 태그 제거
            body_soup = BeautifulSoup(article_body, 'html.parser')
            main_text = body_soup.get_text(separator='\n', strip=True)
            
            # 이미지/비디오 경로 (필요시 확장 가능)
            image_paths = thumbnail_paths.copy()
            video_paths = []
            
            if self._enable_whisper:
            # 동영상 다운로드 로직이 있다면 여기에
                pass

            return ArticleData(
                url=url,
                title=title,
                main_text=main_text,
                image_paths=image_paths,
                video_paths=video_paths,
                source_url=url
            )
            
        except Exception as e:
            logger.error(f"SBS 스크래핑 실패: {e}")
            return ArticleData(url=url, title="오류", main_text=f"스크래핑 실패: {e}", source_url=url)
    
    def _fallback_html_scraping(self, url: str, thumbnail_paths: List[str] = None) -> ArticleData:
        """JSON-LD 실패 시 대안"""
        try:
            response = self.session.get(url, timeout=15)
            soup = BeautifulSoup(response.text, 'html.parser')
            
            title = soup.select_one('h1.title, .article_title')
            title_text = title.get_text(strip=True) if title else '제목 없음'
            
            content = soup.select_one('#articleText, .article_cont')
            main_text = content.get_text(separator='\n', strip=True) if content else '본문 없음'
            
            return ArticleData(
                url=url,
                title=title_text,
                main_text=main_text,
                image_paths=thumbnail_paths or [],
                video_paths=[],
                source_url=url
            )
        except:
            return ArticleData(url=url, title="오류", main_text="HTML 파싱 실패", source_url=url)






# 스크레이퍼 매핑
SCRAPER_MAP = {
    "kbs": KbsScraper(),
    "naver": NaverNewsScraper(),
    "yonhap": YonhapScraper(),
    "sbs": SbsScraper(),
}


class AnalysisEngine:
    """뉴스 분석 엔진 메인 클래스"""
    
    def __init__(self, media_processor):
        self.media_processor = media_processor
        self.gemini_model = None
        self.cache = {}  # 간단한 캐시
        self._initialize_gemini()

    def _initialize_gemini(self):
        """Gemini API 초기화 - 개선된 버전"""
        try:
            config = configparser.ConfigParser()
            config_path = Path('config.ini')
            
            if not config_path.exists():
                logger.error("config.ini 파일을 찾을 수 없습니다")
                self._create_sample_config()
                return
            
            config.read(config_path, encoding='utf-8')
            
            if not config.has_section('gemini') or not config.has_option('gemini', 'api_key'):
                logger.error("config.ini에 Gemini 설정이 없습니다")
                return
            
            api_key = config.get('gemini', 'api_key').strip()
            if not api_key or api_key == 'YOUR_GEMINI_API_KEY_HERE':
                logger.error("유효한 Gemini API 키를 설정해주세요")
                return
                
            genai.configure(api_key=api_key)
            

            # --- 안전 설정 개선 ---
            # 뉴스 분석을 위해 더 관대한 안전 설정 적용
            safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]

            # 모델 설정
            generation_config = {
                "temperature": 0.3,
                "top_p": 0.8,
                "top_k": 40,
                "max_output_tokens": 8192,
                "candidate_count": 1,  # 명시적으로 1개만 요청
            }
            
            self.gemini_model = genai.GenerativeModel(
                'gemini-2.5-flash',
                generation_config=generation_config,
                safety_settings=safety_settings # safety_settings 파라미터 추가!
            )
            
            logger.info("Gemini API 초기화 완료")
            
        except Exception as e:
            logger.error(f"Gemini API 초기화 실패: {e}")
    
    def _create_sample_config(self):
        """샘플 설정 파일 생성"""
        config = configparser.ConfigParser()
        config.add_section('gemini')
        config.set('gemini', 'api_key', 'YOUR_GEMINI_API_KEY_HERE')
        
        with open('config.ini', 'w', encoding='utf-8') as f:
            config.write(f)
        
        logger.info("샘플 config.ini 파일이 생성되었습니다. API 키를 설정해주세요.")

    def get_supported_outlets(self) -> List[str]:
        """지원하는 언론사 목록 반환"""
        return list(SCRAPER_MAP.keys())

    def get_latest_news_list(self, media_outlet: str, max_articles: int = 10) -> List[Dict[str, str]]:
        """최신 뉴스 목록 가져오기"""
        scraper = SCRAPER_MAP.get(media_outlet.lower())
        if not scraper:
            raise ValueError(f"지원하지 않는 언론사: {media_outlet}. 지원 언론사: {self.get_supported_outlets()}")
        
        try:
            return scraper.get_article_list(max_articles=max_articles)
        except Exception as e:
            logger.error(f"뉴스 목록 가져오기 실패: {e}")
            return []
        

    def extract_keywords_from_query(self, user_query: str) -> tuple:
        """
        자연어 질문에서 검색 키워드 추출 (개선 버전)
        
        Returns:
            (keywords: List[str], needs_grouping: bool, is_too_vague: bool)
        """
        if not self.gemini_model:
            return ([user_query.strip()], False, False)
        
        intent_check_prompt = f"""다음 사용자 질문을 분석하세요.

        사용자 질문: "{user_query}"

        **중요**: 
        - 사용자가 "중국인 관련"이라고 하면 **한국 내 중국인 이슈**에만 집중
        - "중국 경제", "중국 정치" 같은 일반 중국 뉴스는 제외
        - **구체적이고 좁은 키워드**만 추출 (예: "중국인 범죄", "중국인 무비자", "중국인 사기")

        **검색 키워드 규칙**:
        1. 최대 3개까지만 (너무 많으면 "기타"가 늘어남)
        2. 각 키워드는 2-4단어로 제한
        3. "~에 대해", "~관련" 같은 불필요한 말 제거

        **예시**:
        - 질문: "최근 중국인 관련 사건" → 키워드: ["중국인 범죄", "중국인 사기"]
        - 질문: "부동산 PF 문제" → 키워드: ["부동산 PF"]

        **날짜 관련 힌트를 반드시 감지하세요**:
        - "최근", "요즘" → 최근 1개월
        - "어제", "오늘" → 오늘
        - "이번 주" → 최근 7일
        - "한 달", "1개월" → 최근 30일
        - "작년" → 1년 전

        다음 3가지 중 하나로 분류:

        1. **구체적 단일 주제** (예: "이재명 1심 선고")
        2. **광범위한 주제** (예: "최근 중국인 관련 사건")
        3. **너무 모호함** (예: "요즘 이슈가 뭐야?")

        JSON 형식으로만 답변:
        {{
            "category": "1" 또는 "2" 또는 "3",
            "reason": "판단 이유",
            "search_keywords": ["단순키워드1", "단순키워드2"],  // ⭐ 실제 검색 가능한 단어만
            "date_range": {{"days": 30}}  // 날짜 힌트 감지 시 일수 지정
        }}"""

        try:
            response = self.gemini_model.generate_content(intent_check_prompt)
            response_text = response.text.strip()
            
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            
            import json
            intent_result = json.loads(response_text)
            
            category = intent_result.get('category', '1')
            keywords = intent_result.get('search_keywords', [user_query])
            

            # ⭐ 이 부분을 추가하세요:
            date_range = intent_result.get('date_range', {})
            days_ago = date_range.get('days', 30)  # 기본값 30일

            logger.info(f"날짜 범위: 최근 {days_ago}일")

            # ⭐ 카테고리 1: 구체적 단일 주제 → 바로 검색
            if category == '1':
                logger.info(f"구체적 질문으로 판단: {keywords}")
                return (keywords, False, False, days_ago)
            
            # ⭐ 카테고리 2: 광범위한 주제 → 검색 후 그룹핑
            elif category == '2':
                logger.info(f"광범위한 질문으로 판단: {keywords}")
                return (keywords, True, False)  # needs_grouping=True
            
            # ⭐ 카테고리 3: 너무 모호함 → 추천 키워드 제공
            else:
                logger.info("너무 모호한 질문 - 추천 키워드 생성")
                
            suggestion_prompt = f"""사용자가 "{user_query}"라고 물었습니다.
            이 질문은 너무 모호합니다. 다음 3가지 카테고리로 구체적인 검색 키워드를 제안하세요:

            1. **정치/사회**: 정치, 법률, 사회 이슈 관련
            2. **경제/산업**: 경제, 기업, 부동산, 주식 관련
            3. **국제/안보**: 외교, 국제 분쟁, 안보 관련

            각 카테고리당 2-3개씩 총 6-9개 제안.

            JSON 형식으로만 답변:
            {{
                "categories": {{
                    "정치·사회": ["추천1", "추천2", "추천3"],
                    "경제·산업": ["추천1", "추천2"],
                    "국제·안보": ["추천1", "추천2"]
                }},
                "popular_now": ["현재 가장 많이 검색되는 주제 1개"]
            }}"""
                            
            sugg_response = self.gemini_model.generate_content(suggestion_prompt)
            sugg_text = sugg_response.text.strip()
                
            if '```json' in sugg_text:
                sugg_text = sugg_text.split('```json')[1].split('```')[0].strip()
                
            suggestion_data = json.loads(sugg_text)
            suggestions = suggestion_data.get('suggestions', [])
                
            return ([], False, True, suggestions)  # is_too_vague=True
        
        except Exception as e:
            logger.error(f"의도 파악 실패: {e}")
            return ([user_query.strip()], False, False)
   


    def calculate_topic_importance(self, topic: str, articles: List[Dict], 
                                user_query: str, all_articles_count: int) -> float:
        """
        객관적 데이터 + 사용자 의도를 결합한 중요도 계산
        
        Args:
            topic: 주제명 (예: "캄보디아 사기단")
            articles: 해당 주제의 기사 리스트
            user_query: 사용자 원래 질문 (예: "최근 중국인 관련 사건")
            all_articles_count: 전체 기사 수
        
        Returns:
            0~100 사이의 중요도 점수
        """
        try:
            # ========================================
            # 1️⃣ 객관적 점수 (60%) - 주관 없음
            # ========================================
            
            # 1-1. 기사 수 비율 (전체의 몇 %인가?)
            article_ratio = len(articles) / max(all_articles_count, 1)
            article_score = min(article_ratio * 100, 25)  # 최대 25점
            
            # 1-2. 언론사 다양성 (여러 언론사가 다루는가?)
            outlets = set(art.get('outlet', 'unknown') for art in articles)
            outlet_diversity_score = len(outlets) * 10  # KBS+SBS=20점, 한쪽만=10점
            
            # 1-3. 최신성 (최근 24시간 내 기사가 많은가?)
            from datetime import datetime, timedelta
            recent_count = 0
            now = datetime.now()
            
            for article in articles:
                date_str = article.get('date', '')
                if date_str:
                    try:
                        # "2025.10.15" 형식 파싱
                        article_date = datetime.strptime(date_str, "%Y.%m.%d")
                        if (now - article_date).days <= 1:  # 최근 24시간
                            recent_count += 1
                    except:
                        pass
            
            recency_score = (recent_count / len(articles)) * 15 if articles else 0
            
            objective_score = article_score + outlet_diversity_score + recency_score
            
            # ========================================
            # 2️⃣ 사용자 의도 점수 (40%)
            # ========================================
            
            # 2-1. 검색 키워드 추출 (사용자 질문에서)
            import re
            # 한글 2-4글자 명사 추출 (간단한 방법)
            query_keywords = re.findall(r'[가-힣]{2,4}', user_query)
            # 불용어 제거
            stopwords = {'최근', '관련', '사건', '이슈', '뉴스', '있는', '대해', '알려', '찾아'}
            query_keywords = [kw for kw in query_keywords if kw not in stopwords]
            
            # 2-2. 주제명에 키워드 포함 여부
            topic_match_score = 0
            for keyword in query_keywords[:3]:  # 최대 3개 키워드만
                if keyword in topic:
                    topic_match_score += 10  # 키워드 1개당 10점
            
            # 2-3. 기사 제목에 키워드 평균 등장 횟수
            keyword_freq = 0
            for article in articles:
                title = article.get('title', '')
                for keyword in query_keywords[:3]:
                    keyword_freq += title.count(keyword)
            
            avg_keyword_freq = keyword_freq / len(articles) if articles else 0
            keyword_freq_score = min(avg_keyword_freq * 5, 20)  # 최대 20점
            
            intent_score = topic_match_score + keyword_freq_score
            
            # ========================================
            # 3️⃣ 최종 점수 계산 (가중 평균)
            # ========================================
            final_score = (objective_score * 0.6) + (intent_score * 0.4)
            
            # ========================================
            # 4️⃣ 특수 규칙 (선택적)
            # ========================================
            # "기타" 주제는 자동으로 패널티
            if topic == "기타":
                final_score *= 0.5  # 50% 감점
            
            # 점수 범위 제한
            final_score = max(0, min(final_score, 100))
            
            logger.info(f"""
    ┌─ 주제 중요도 계산: '{topic}' 
    ├─ 📊 객관 점수: {objective_score:.1f}/60
    │  ├─ 기사 비율: {article_score:.1f}/25 ({len(articles)}/{all_articles_count})
    │  ├─ 언론사: {outlet_diversity_score:.1f}/20 ({len(outlets)}개사)
    │  └─ 최신성: {recency_score:.1f}/15 (최근 {recent_count}개)
    ├─ 🎯 의도 점수: {intent_score:.1f}/40
    │  ├─ 주제 매칭: {topic_match_score:.1f}/30
    │  └─ 제목 빈도: {keyword_freq_score:.1f}/20
    └─ ✅ 최종 점수: {final_score:.1f}/100
            """)
            
            return final_score
            
        except Exception as e:
            logger.error(f"중요도 계산 실패: {e}")
            import traceback
            traceback.print_exc()
            return 50.0  # 에러 시 중간값


    def search_multi_outlet(self, query: str, outlets: List[str] = None, 
                        max_per_outlet: int = 10,
                        start_date: str = None,  # ⭐ 추가
                        end_date: str = None) -> Dict[str, List[Dict]]:  # ⭐ 추가
        """여러 언론사에서 동시 검색"""
        if outlets is None:
            outlets = ['kbs', 'sbs']
        
        logger.info(f"다중 검색: {outlets}, 키워드: '{query}', 기간: {start_date}~{end_date}")
        
        all_results = {}
        
        for outlet in outlets:
            scraper = SCRAPER_MAP.get(outlet.lower())
            if not scraper:
                continue
            
            try:
                articles = scraper.search_articles(
                    query=query,
                    max_articles=max_per_outlet,
                    start_date=start_date,  # ⭐ 전달
                    end_date=end_date        # ⭐ 전달
                )
                all_results[outlet] = articles
                logger.info(f"{outlet.upper()}: {len(articles)}개")
                
            except Exception as e:
                logger.error(f"{outlet} 검색 실패: {e}")
                all_results[outlet] = []
        
        return all_results


    def analyze_multiple_articles(self, articles_by_outlet: Dict[str, List[Dict]], 
                                original_query: str,
                                enable_ocr: bool = False,
                                enable_whisper: bool = False) -> Dict[str, Any]:
        """여러 기사를 종합 분석 - 핵심 기능!"""
        
        logger.info("=== 종합 분석 시작 ===")
        
        # 1단계: 모든 기사 본문 수집
        all_articles_content = []
        article_metadata = []
        
        for outlet, articles in articles_by_outlet.items():
            for article in articles[:5]:  # 언론사당 최대 5개
                try:
                    logger.info(f"[{outlet}] {article['title'][:50]}... 수집 중")
                    
                    scraper = SCRAPER_MAP.get(outlet.lower())
                    article_data = scraper.scrape_article_content(
                        article['url'],
                        thumbnail_url=article.get('thumbnail_url'),
                        enable_whisper=enable_whisper  # ⭐ 파라미터 전달
                    )
                    
                    # OCR/Whisper 선택적 실행
                    if enable_ocr and article_data.image_paths:
                        self._process_images_ocr(article_data)
                    
                    if enable_whisper and article_data.video_paths:
                        self._process_videos_whisper(article_data)
                    
                    all_articles_content.append({
                        'outlet': outlet,
                        'title': article_data.title,
                        'content': article_data.main_text,
                        'url': article_data.url,
                        'ocr': article_data.ocr_texts,
                        'whisper': article_data.whisper_texts
                    })
                    
                    article_metadata.append({
                        'outlet': outlet,
                        'title': article_data.title,
                        'url': article_data.url
                    })
                    
                except Exception as e:
                    logger.error(f"기사 수집 실패: {e}")
                    continue
        
        if not all_articles_content:
            return {
                'error': '분석할 기사를 수집하지 못했습니다.',
                'articles': []
            }
        
        logger.info(f"총 {len(all_articles_content)}개 기사 수집 완료")
        
        # 2단계: Gemini로 종합 분석
        analysis_result = self._generate_comprehensive_analysis(
            all_articles_content,
            original_query
        )
        
        # 3단계: 꼬리 질문 생성
        follow_up_questions = self._generate_follow_up_questions(
            analysis_result,
            original_query
        )

        wordcloud_image = self.generate_wordcloud(all_articles_content)
        
        return {
            'summary': analysis_result.get('summary', ''),
            'key_points': analysis_result.get('key_points', []),
            'controversies': analysis_result.get('controversies', []),
            'outlet_comparison': analysis_result.get('outlet_comparison', {}),
            'keywords': analysis_result.get('keywords', []),
            'follow_up_questions': follow_up_questions,
            'source_articles': article_metadata,
            'total_articles': len(all_articles_content),
            'wordcloud_image': wordcloud_image  # ⭐ 추가
        }

    def group_articles_by_topic(self, articles_by_outlet: Dict[str, List[Dict]], 
                            original_query: str) -> Dict[str, List[Dict]]:
        """
        수집된 기사들을 주제별로 자동 그룹핑
        예: "최근 중국인 관련" → "제주도 무비자", "명동 소란", "유학생 증가" 등으로 분류
        """
        if not self.gemini_model:
            return {"전체": articles_by_outlet}
        
        # ✅ 수정 후 (analyzer_engine.py 470번째 줄)
        all_titles = []
        for outlet, articles in articles_by_outlet.items():
            for article in articles[:30]:  # ⭐ 10 → 30으로 변경 (최대 60개)
                all_titles.append({
                    'title': article['title'],
                    'url': article['url'],
                    'outlet': outlet
                })
        
        if len(all_titles) < 3:
            return {"전체": articles_by_outlet}
        
        # Gemini로 주제 분류
        titles_text = "\n".join([f"{i+1}. [{art['outlet']}] {art['title']}" 
                                for i, art in enumerate(all_titles)])
        
        grouping_prompt = f"""다음 뉴스 기사 제목들을 분석하여 주제별로 그룹핑하세요.

        사용자 질문: "{original_query}"

        기사 제목 목록 (총 {len(all_titles)}개):
        {titles_text}

        **중요 규칙**:
        1. 3-6개의 주제 그룹으로 분류
        2. **모든 기사를 반드시 어느 한 그룹에 포함**시켜야 합니다
        3. 주제가 모호한 기사는 "기타" 그룹에 할당
        4. 각 주제는 구체적이고 명확한 이름으로
        5. 비슷한 내용끼리 묶되, 그룹당 최소 2개 이상의 기사

        JSON 형식으로만 답변:
        {{
            "groups": [
                {{
                    "topic": "주제1 이름",
                    "article_numbers": [1, 3, 5],
                    "summary": "이 그룹의 핵심 내용 한 줄 요약"
                }},
                {{
                    "topic": "주제2 이름",
                    "article_numbers": [2, 4],
                    "summary": "이 그룹의 핵심 내용 한 줄 요약"
                }},
                {{
                    "topic": "기타",
                    "article_numbers": [6, 7, ...],
                    "summary": "분류하기 애매한 기사들"
                }}
            ]
        }}"""

        try:
            response = self.gemini_model.generate_content(grouping_prompt)
            response_text = response.text.strip()
            
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            
            import json
            grouping_result = json.loads(response_text)
            
            # 그룹핑 결과를 딕셔너리로 변환
            grouped = {}
            assigned_indices = set()

            for group in grouping_result.get('groups', []):
                topic = group['topic']
                summary = group.get('summary', '')  # ⭐ 그룹 요약 저장
                grouped[topic] = {
                    'articles': [],
                    'summary': summary  # ⭐ 추가
                }
                
                for num in group['article_numbers']:
                    if 0 <= num - 1 < len(all_titles):
                        article_info = all_titles[num - 1]
                        grouped[topic]['articles'].append(article_info)
                        assigned_indices.add(num - 1)

            # ⭐⭐⭐ 누락된 기사를 "기타" 그룹에 자동 추가 ⭐⭐⭐
            unassigned = []
            for i, article in enumerate(all_titles):
                if i not in assigned_indices:
                    unassigned.append(article)

            if unassigned:
                if "기타" not in grouped:
                    grouped["기타"] = {
                        'articles': unassigned,
                        'summary': "분류하기 애매한 기타 기사들"
                    }
                else:
                    grouped["기타"]['articles'].extend(unassigned)
                
                logger.info(f"⚠️ {len(unassigned)}개 누락 기사를 '기타' 그룹에 추가")

            logger.info(f"✅ {len(grouped)}개 주제로 그룹핑 완료: {list(grouped.keys())}")
            logger.info(f"총 기사 수: {sum(len(g['articles']) for g in grouped.values())} / {len(all_titles)}")

            return grouped
            
        except Exception as e:
            logger.error(f"그룹핑 실패: {e}")
            return {"전체": articles_by_outlet}



    def _generate_comprehensive_analysis(self, articles: List[Dict], query: str) -> Dict[str, Any]:
        """Gemini로 종합 분석 생성 - 핵심!"""
        
        if not self.gemini_model:
            return {
                'summary': 'Gemini API가 초기화되지 않았습니다.',
                'key_points': [],
                'controversies': [],
                'outlet_comparison': {},
                'keywords': []
            }
        
        # 기사 내용 정리
        articles_text = ""
        for i, article in enumerate(articles, 1):
            articles_text += f"\n\n--- 기사 {i} [{article['outlet'].upper()}] ---\n"
            articles_text += f"제목: {article['title']}\n"
            articles_text += f"내용: {article['content'][:1500]}...\n"  # 너무 길면 자르기
        
        prompt = f"""당신은 뉴스 분석 전문가입니다. 다음 여러 기사를 종합 분석하여 사용자에게 명확한 인사이트를 제공하세요.

    **사용자 질문**: "{query}"

    **수집된 기사들**:
    {articles_text}

    ---

    **요구사항**:
    다음 형식의 JSON으로 답변해주세요. JSON 외의 다른 텍스트는 절대 포함하지 마세요.

    {{
    "summary": "5-7문장으로 사건의 전체적인 흐름 요약 (누가, 언제, 어디서, 무엇을, 어떻게, 왜)",
    "key_points": [
        "핵심 포인트 1",
        "핵심 포인트 2",
        "핵심 포인트 3"
    ],
    "controversies": [
        {{
        "title": "쟁점 1 제목",
        "description": "쟁점 1 설명 (2-3문장)"
        }},
        {{
        "title": "쟁점 2 제목",
        "description": "쟁점 2 설명 (2-3문장)"
        }}
    ],
    "outlet_comparison": {{
        "kbs": "KBS의 보도 특징 (강조점, 어조)",
        "sbs": "SBS의 보도 특징 (강조점, 어조)"
    }},
    "keywords": ["키워드1", "키워드2", "키워드3", "키워드4", "키워드5"]
    }}

    **중요**: 반드시 유효한 JSON 형식으로만 답변하세요."""

        try:
            response = self.gemini_model.generate_content(prompt)
            response_text = response.text.strip()
            
            # JSON 추출 (```json ... ``` 제거)
            if '```json' in response_text:
                response_text = response_text.split('```json')[1].split('```')[0].strip()
            elif '```' in response_text:
                response_text = response_text.split('```')[1].split('```')[0].strip()
            
            import json
            result = json.loads(response_text)
            
            logger.info("✅ 종합 분석 완료")
            return result
            
        except json.JSONDecodeError as e:
            logger.error(f"JSON 파싱 실패: {e}")
            logger.error(f"응답 내용: {response_text[:500]}")
            
            # 파싱 실패 시 기본 구조 반환
            return {
                'summary': response_text[:500] if response_text else '분석 실패',
                'key_points': [],
                'controversies': [],
                'outlet_comparison': {},
                'keywords': []
            }
        except Exception as e:
            logger.error(f"종합 분석 실패: {e}")
            return {
                'summary': f'분석 중 오류 발생: {str(e)}',
                'key_points': [],
                'controversies': [],
                'outlet_comparison': {},
                'keywords': []
            }


    def _generate_follow_up_questions(self, analysis: Dict, original_query: str) -> List[str]:
        """꼬리 질문 3개 생성"""
        
        if not self.gemini_model:
            return [
                "이 사건의 배경은 무엇인가요?",
                "앞으로 어떻게 될까요?",
                "다른 나라는 어떤가요?"
            ]
        
        prompt = f"""다음 뉴스 분석 결과를 본 사용자가 추가로 궁금해할 만한 질문 3개를 생성하세요.

    **원래 질문**: "{original_query}"

    **분석 요약**: 
    {analysis.get('summary', '')}

    **요구사항**:
    1. 자연스러운 구어체 질문으로 작성
    2. 분석 결과에서 자연스럽게 이어지는 질문
    3. 각 질문은 한 줄로 끝내기
    4. 번호나 특수문자 없이 질문만 출력
    5. 각 질문은 줄바꿈으로 구분

    예시:
    이 정책이 일반 국민에게는 어떤 영향을 줄까요?
    다른 나라는 이 문제를 어떻게 해결했나요?
    전문가들은 이 상황을 어떻게 평가하나요?"""

        try:
            response = self.gemini_model.generate_content(prompt)
            questions_text = response.text.strip()
            
            # 줄바꿈으로 분리
            questions = [q.strip() for q in questions_text.split('\n') if q.strip()]
            
            # 정확히 3개만 반환
            return questions[:3] if len(questions) >= 3 else questions + [
                "이 사건의 역사적 배경은 무엇인가요?",
                "앞으로 어떻게 전개될까요?",
                "관련된 다른 이슈는 무엇이 있나요?"
            ][:3 - len(questions)]
            
        except Exception as e:
            logger.error(f"꼬리 질문 생성 실패: {e}")
            return [
                "이 사건의 배경은 무엇인가요?",
                "앞으로 어떻게 될까요?",
                "전문가들의 의견은 어떤가요?"
            ]

# ==================== ⭐ 여기까지 추가 ⭐ ====================

    def generate_wordcloud(self, articles_content: List[Dict]) -> str:
        """
        기사들의 내용을 분석하여 워드 클라우드 이미지를 생성하고 Base64로 반환
        (Java 불필요 - 간단한 한국어 처리 사용)
        """
        try:
            logger.info("워드 클라우드 생성 시작...")
            
            # 1. 모든 기사 본문 합치기
            all_text = " ".join([article['content'] for article in articles_content])
            
            if not all_text or len(all_text) < 50:
                logger.warning("텍스트가 너무 짧아 워드 클라우드를 생성할 수 없습니다")
                return ""
            
            # 2. 간단한 한국어 명사 추출 (정규식 기반 - Java 불필요)
            import re
            
            # 한글 2-6글자 단어 추출
            korean_words = re.findall(r'[가-힣]{2,6}', all_text)
            
            # ✅ 수정 후 (analyzer_engine.py 760번째 줄)
            stopwords = {
                # 기본 조사/어미
                '이', '가', '을', '를', '은', '는', '에', '에서', '에게', '으로', '로', '의', '도', '만', '까지', '부터',
                '와', '과', '하고', '이나', '나', '든지', '던지', '라도', '마저', '조차', '뿐', '밖에', '처럼',
                
                # 지시어/대명사
                '그', '저', '이', '그것', '저것', '이것', '그곳', '저곳', '여기', '거기', '저기',
                '그는', '그녀', '그들', '우리', '나', '너', '자신', '당신',
                
                # 동사 어간 (자주 나오는 것들)
                '하다', '되다', '있다', '없다', '이다', '아니다', '같다', '많다', '크다', '작다',
                '않다', '못하다', '좋다', '나쁘다', '싶다', '보다', '주다', '받다', '가다', '오다',
                
                # 뉴스 상투어
                '기자', '뉴스', '것', '등', '및', '수', '년', '월', '일', '시', '분',
                '대', '위', '씨', '명', '개', '번', '곳', '때', '중', '더', '또', '매우',
                '통해', '따라', '대한', '위한', '관련', '지난', '최근', '다음', '이번', '오늘', '어제', '내일',
                '기사', '보도', '취재', '인터뷰', '발표', '밝혔다', '전했다', '말했다', '했다',
                
                # 접속사/부사
                '그러나', '하지만', '그래서', '따라서', '그리고', '또한', '또는', '즉', '만약', '만일',
                '매우', '너무', '정말', '참', '과연', '아마', '혹시', '결국', '다시', '다만',
                
                # 단위/숫자 관련
                '천', '만', '억', '조', '개', '명', '건', '회', '번', '차', '대', '권', '장', '곳',
                
                # 기타 불필요한 단어
                '때문', '만큼', '정도', '인해', '의해', '위해', '통해', '대해', '거나', '든지',
                '입니다', '습니다', '있습니다', '없습니다', '합니다', '됩니다', '있는', '없는', '하는', '되는',
                '한다', '된다', '있고', '없고', '하고', '되고', '있어', '없어', '해서', '되어'
            }
            
            filtered_words = [word for word in korean_words 
                            if word not in stopwords and len(word) >= 2]
            
            # 4. 단어 빈도 계산
            from collections import Counter
            word_counts = Counter(filtered_words)
            
            # 상위 80개 단어만 사용
            top_words = dict(word_counts.most_common(80))
            
            if not top_words:
                logger.warning("추출된 단어가 없습니다")
                return ""
            
            logger.info(f"추출된 주요 단어 수: {len(top_words)}")
            
            # 5. 워드 클라우드 생성
            import platform
            
            if platform.system() == 'Windows':
                font_path = 'C:/Windows/Fonts/malgun.ttf'
            elif platform.system() == 'Darwin':
                font_path = '/System/Library/Fonts/AppleSDGothicNeo.ttc'
            else:
                font_path = '/usr/share/fonts/truetype/nanum/NanumGothic.ttf'
            
            wordcloud = WordCloud(
                font_path=font_path,
                width=800,
                height=400,
                background_color='white',
                colormap='viridis',
                relative_scaling=0.5,
                min_font_size=10
            ).generate_from_frequencies(top_words)
            
            # 6. 이미지를 메모리에 저장
            import matplotlib
            matplotlib.use('Agg')  # GUI 없이 실행
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(10, 5))
            plt.imshow(wordcloud, interpolation='bilinear')
            plt.axis('off')
            plt.tight_layout(pad=0)
            
            from io import BytesIO
            buffer = BytesIO()
            plt.savefig(buffer, format='png', dpi=100, bbox_inches='tight')
            buffer.seek(0)
            plt.close()
            
            # 7. Base64로 인코딩
            import base64
            image_base64 = base64.b64encode(buffer.read()).decode('utf-8')
            
            logger.info("워드 클라우드 생성 완료")
            return image_base64
            
        except Exception as e:
            logger.error(f"워드 클라우드 생성 실패: {e}")
            import traceback
            traceback.print_exc()
            return ""




    def run_single_article_analysis(self, url: str, media_outlet: str, update_callback=None, thumbnail_url: str = None, enable_ocr: bool = True, enable_whisper: bool = True) -> ArticleData:
        """단일 기사 분석 실행 - 개선된 버전"""
        if update_callback is None:
            update_callback = lambda x: logger.info(x)
            
        scraper = SCRAPER_MAP.get(media_outlet.lower())
        if not scraper:
            raise ValueError(f"지원하지 않는 언론사: {media_outlet}. 지원 언론사: {self.get_supported_outlets()}")

        try:
            # 1단계: 뉴스 콘텐츠 수집
            update_callback("1/4: 뉴스 콘텐츠 수집 중...")
            article_data = scraper.scrape_article_content(url, thumbnail_url=thumbnail_url)
            
            if not article_data.main_text or "찾을 수 없습니다" in article_data.main_text:
                logger.warning("본문 내용이 부족합니다")
            
            # 2단계: 미디어 분석 (OCR) - ⭐ 조건부 실행
            if enable_ocr:
                update_callback("2/4: 이미지 OCR 분석 중...")
                self._process_images_ocr(article_data)
            else:
                update_callback("2/4: 이미지 OCR 건너뜀 (비활성화)")
            
            # 3단계: 미디어 분석 (음성인식) - ⭐ 조건부 실행
            if enable_whisper:
                update_callback("3/4: 동영상 음성인식 중...")
                self._process_videos_whisper(article_data)
            else:
                update_callback("3/4: 동영상 음성인식 건너뜀 (비활성화)")
            
            # 4단계: AI 종합 분석
            update_callback("4/4: AI 종합 분석 중...")
            self._generate_ai_analysis(article_data)
            
            update_callback("분석 완료!")
            return article_data
            
        except Exception as e:
            logger.error(f"기사 분석 중 오류 발생: {e}")
            update_callback(f"분석 실패: {str(e)}")
            raise
    
    def _process_images_ocr(self, article_data: ArticleData):
        """이미지 OCR 처리"""
        if not self.media_processor:
            return
            
        for img_path in article_data.image_paths:
            try:
                if os.path.exists(img_path):
                    ocr_result = self.media_processor.ocr_image(img_path)
                    if ocr_result and ocr_result.strip():
                        article_data.ocr_texts[os.path.basename(img_path)] = ocr_result
                else:
                    logger.warning(f"이미지 파일을 찾을 수 없음: {img_path}")
            except Exception as e:
                logger.error(f"OCR 처리 실패 {img_path}: {e}")
    
    def _process_videos_whisper(self, article_data: ArticleData):
        """동영상 음성인식 처리"""
        if not self.media_processor:
            return
            
        for video_path in article_data.video_paths:
            try:
                if os.path.exists(video_path):
                    whisper_result = self.media_processor.transcribe_video(video_path)
                    if whisper_result and whisper_result.strip():
                        article_data.whisper_texts[os.path.basename(video_path)] = whisper_result
                else:
                    logger.warning(f"동영상 파일을 찾을 수 없음: {video_path}")
            except Exception as e:
                logger.error(f"음성인식 처리 실패 {video_path}: {e}")
    
    def _generate_ai_analysis(self, article_data: ArticleData):
        """AI 분석 생성 - 안전 필터링 대응 (수정됨)"""
        if not self.gemini_model:
            article_data.gemini_summary = "Gemini API가 초기화되지 않아 AI 분석을 수행할 수 없습니다."
            return
        
        try:
            prompt = self._create_analysis_prompt(article_data)
            response = self.gemini_model.generate_content(prompt)
            
            # ✅ 1단계: 먼저 response.text로 직접 접근 시도 (가장 간단한 방법)
            try:
                article_data.gemini_summary = response.text
                logger.info("AI 분석 정상 완료")
                return
            except ValueError as e:
                # response.text 접근 실패 시 (안전 필터링 등) 아래 로직 진행
                logger.warning(f"response.text 접근 실패: {e}")
            
            # ✅ 2단계: candidates 체크
            if not response.candidates:
                article_data.gemini_summary = "응답 후보가 생성되지 않았습니다.\n\n"
                article_data.gemini_summary += self._create_simple_summary(article_data)
                return
            
            candidate = response.candidates[0]
            
            # ✅ 3단계: finish_reason을 문자열로 변환하여 체크
            finish_reason_str = str(candidate.finish_reason) if hasattr(candidate, 'finish_reason') else 'UNKNOWN'
            logger.info(f"Finish reason: {finish_reason_str}")
            
            # ✅ 4단계: finish_reason 패턴 매칭 (정수/문자열/enum 모두 대응)
            if 'STOP' in finish_reason_str or finish_reason_str == '1':
                # 정상 완료
                try:
                    if hasattr(candidate.content, 'parts') and candidate.content.parts:
                        article_data.gemini_summary = candidate.content.parts[0].text
                        logger.info("정상 분석 완료 (STOP)")
                    else:
                        article_data.gemini_summary = "응답이 생성되었지만 내용을 가져올 수 없습니다."
                except Exception as e:
                    logger.error(f"텍스트 추출 실패: {e}")
                    article_data.gemini_summary = "응답 처리 중 오류 발생"
            
            elif 'SAFETY' in finish_reason_str or finish_reason_str == '2':
                # 안전 필터링
                logger.warning("안전 필터링 발동")
                article_data.gemini_summary = self._handle_safety_filter(article_data)
            
            elif 'RECITATION' in finish_reason_str or finish_reason_str == '3':
                # 저작권 문제
                logger.warning("저작권 문제 감지")
                article_data.gemini_summary = "저작권 문제로 인해 분석을 완료할 수 없습니다.\n\n"
                article_data.gemini_summary += self._create_simple_summary(article_data)
            
            elif 'MAX_TOKENS' in finish_reason_str or 'LENGTH' in finish_reason_str:
                # 토큰 제한
                logger.warning("토큰 제한 도달")
                try:
                    # 불완전하더라도 생성된 내용 사용
                    if hasattr(candidate.content, 'parts') and candidate.content.parts:
                        article_data.gemini_summary = candidate.content.parts[0].text
                        article_data.gemini_summary += "\n\n[참고: 응답이 길이 제한으로 잘렸을 수 있습니다]"
                    else:
                        article_data.gemini_summary = self._create_simple_summary(article_data)
                except:
                    article_data.gemini_summary = self._create_simple_summary(article_data)
            
            else:
                # 기타 알 수 없는 이유
                logger.warning(f"알 수 없는 완료 상태: {finish_reason_str}")
                article_data.gemini_summary = f"알 수 없는 완료 상태 ({finish_reason_str})\n\n"
                article_data.gemini_summary += self._create_simple_summary(article_data)
                
        except Exception as e:
            logger.error(f"Gemini 분석 중 예외 발생: {e}")
            import traceback
            traceback.print_exc()
            article_data.gemini_summary = f"AI 분석 중 오류 발생: {str(e)}\n\n"
            article_data.gemini_summary += self._create_simple_summary(article_data)

    def _handle_safety_filter(self, article_data: ArticleData) -> str:
        """안전 필터링 발생시 대체 분석"""
        return f"""📋 기본 분석 보고서 (AI 안전 필터링으로 인한 대체 분석)

    🎯 기사 개요
    • 제목: {article_data.title}
    • 본문 길이: {len(article_data.main_text)}자
    • 이미지: {len(article_data.image_paths)}개
    • 동영상: {len(article_data.video_paths)}개

    📝 내용 요약
    {self._create_simple_summary(article_data)}

    💡 참고사항
    AI 안전 필터링으로 인해 상세 분석을 제공할 수 없습니다. 
    기사 내용에 민감한 주제가 포함되어 있을 수 있습니다."""

    def _create_simple_summary(self, article_data: ArticleData) -> str:
        """간단한 요약 생성 (AI 없이)"""
        text = article_data.main_text
        if not text or len(text) < 50:
            return "본문 내용이 충분하지 않아 요약을 생성할 수 없습니다."
        
        # 간단한 키워드 기반 요약
        sentences = [s.strip() for s in text.split('.') if len(s.strip()) > 20]
        
        # 처음 3문장 또는 200자까지만 요약으로 사용
        summary_sentences = sentences[:3]
        summary = '. '.join(summary_sentences)
        
        if len(summary) > 200:
            summary = summary[:200] + "..."
        
        return summary

    def _create_analysis_prompt(self, data: ArticleData) -> str:
        """Gemini용 분석 프롬프트 - 단순화 버전"""
        
        # OCR, Whisper 텍스트 정리 (기존 로직 유지)
        ocr_content = ""
        if data.ocr_texts:
            ocr_items = [f"- {fn}: {txt.strip()}" for fn, txt in data.ocr_texts.items() if txt.strip()]
            ocr_content = "\n".join(ocr_items) if ocr_items else "No image text extracted"
        else:
            ocr_content = "No image text extracted"
        
        whisper_content = ""
        if data.whisper_texts:
            whisper_items = [f"- {fn}: {txt.strip()}" for fn, txt in data.whisper_texts.items() if txt.strip()]
            whisper_content = "\n".join(whisper_items) if whisper_items else "No video transcript available"
        else:
            whisper_content = "No video transcript available"
        
        # ✅ 테스트 코드와 동일한 단순한 구조
        prompt = f"""[OBJECTIVE]
    Analyze the following Korean news article. Extract factual information and provide structured analysis.

    [INPUT DATA]
    - Article Title: {data.title}
    - URL: {data.url}
    - Collection Time: {data.scraped_at}

    - Main Body Text:
    ---
    {data.main_text}
    ---

    - Image OCR Results:
    {ocr_content}

    - Video Transcript:
    {whisper_content}

    [REQUESTED OUTPUT FORMAT]
    Provide analysis in the following structure (in Korean):

    ## 핵심 내용 요약
    [2-3 sentences summarizing the main topic]

    ## 주요 사실
    - [Key fact 1]
    - [Key fact 2]
    - [Key fact 3]

    ## 배경 및 맥락
    [Brief background context]

    ## 예상 영향
    - 단기: [Short-term implications]
    - 장기: [Long-term implications]

    ## 멀티미디어 분석
    [If OCR or transcript data exists, explain how they relate to the main text]

    Keep the analysis between 800-1200 characters."""
        
        return prompt

    def run_batch_analysis(self, media_outlet: str, max_articles: int = 5, update_callback=None) -> List[ArticleData]:
        """배치 분석 실행"""
        if update_callback is None:
            update_callback = lambda x: logger.info(x)
        
        results = []
        
        try:
            # 뉴스 목록 가져오기
            update_callback(f"{media_outlet}에서 뉴스 목록 가져오는 중...")
            articles = self.get_latest_news_list(media_outlet, max_articles)
            
            if not articles:
                update_callback("분석할 뉴스가 없습니다.")
                return results
            
            update_callback(f"{len(articles)}개 기사 분석 시작...")
            
            for i, article in enumerate(articles, 1):
                try:
                    update_callback(f"[{i}/{len(articles)}] {article['title'][:50]}... 분석 중")
                    result = self.run_single_article_analysis(
                        article['url'], 
                        media_outlet, 
                        lambda msg: update_callback(f"  └ {msg}")
                    )
                    results.append(result)
                    time.sleep(2)  # 서버 부하 방지
                except Exception as e:
                    logger.error(f"기사 분석 실패: {article['url']}, {e}")
                    update_callback(f"  └ 실패: {str(e)}")
                    continue
            
            update_callback(f"배치 분석 완료: {len(results)}/{len(articles)}개 성공")
            return results
            
        except Exception as e:
            logger.error(f"배치 분석 실패: {e}")
            update_callback(f"배치 분석 실패: {str(e)}")
            return results
    
    def save_analysis_results(self, results: List[ArticleData], filename: str = None) -> str:
        """분석 결과 저장"""
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"news_analysis_{timestamp}.json"
        
        try:
            # JSON 직렬화 가능한 형태로 변환
            serializable_results = []
            for result in results:
                result_dict = {
                    'url': result.url,
                    'title': result.title,
                    'main_text': result.main_text,
                    'image_paths': result.image_paths,
                    'video_paths': result.video_paths,
                    'ocr_texts': result.ocr_texts,
                    'whisper_texts': result.whisper_texts,
                    'gemini_summary': result.gemini_summary,
                    'source_url': result.source_url,
                    'scraped_at': result.scraped_at
                }
                serializable_results.append(result_dict)
            
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(serializable_results, f, ensure_ascii=False, indent=2)
            
            logger.info(f"분석 결과 저장 완료: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"결과 저장 실패: {e}")
            raise

    def load_analysis_results(self, filename: str) -> List[ArticleData]:
        """저장된 분석 결과 불러오기"""
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            results = []
            for item in data:
                article_data = ArticleData(
                    url=item['url'],
                    title=item['title'],
                    main_text=item['main_text'],
                    image_paths=item.get('image_paths', []),
                    video_paths=item.get('video_paths', []),
                    ocr_texts=item.get('ocr_texts', {}),
                    whisper_texts=item.get('whisper_texts', {}),
                    gemini_summary=item.get('gemini_summary', ''),
                    source_url=item.get('source_url', ''),
                    scraped_at=item.get('scraped_at', '')
                )
                results.append(article_data)
            
            logger.info(f"분석 결과 불러오기 완료: {filename}, {len(results)}개 기사")
            return results
            
        except Exception as e:
            logger.error(f"결과 불러오기 실패: {e}")
            raise

    def generate_summary_report(self, results: List[ArticleData]) -> str:
        """종합 보고서 생성"""
        if not results:
            return "분석된 기사가 없습니다."
        
        if not self.gemini_model:
            return "Gemini API가 초기화되지 않아 종합 보고서를 생성할 수 없습니다."
        
        try:
            # 기사들의 핵심 정보 추출
            articles_summary = []
            for i, result in enumerate(results, 1):
                summary = f"{i}. {result.title}\n"
                summary += f"   - URL: {result.url}\n"
                summary += f"   - 분석: {result.gemini_summary[:200]}...\n"
                articles_summary.append(summary)
            
            prompt = f"""다음은 {len(results)}개의 뉴스 기사에 대한 개별 분석 결과입니다.
이를 바탕으로 전체적인 뉴스 트렌드와 패턴을 분석한 종합 보고서를 작성해주세요.

**개별 기사 분석 결과:**
{chr(10).join(articles_summary)}

**종합 보고서 작성 요구사항:**
1. 주요 뉴스 트렌드 식별
2. 공통 주제나 연관성 분석  
3. 사회적 이슈의 우선순위
4. 향후 전망 및 예측
5. 시사점 및 제언

800-1000자 분량으로 작성해주세요."""

            response = self.gemini_model.generate_content(prompt)
            return response.text
            
        except Exception as e:
            logger.error(f"종합 보고서 생성 실패: {e}")
            return f"종합 보고서 생성 실패: {str(e)}"


class MediaProcessor:
    """미디어 처리 클래스 (OCR, 음성인식 등)"""
    
    def __init__(self):
        self.setup_done = False
        self._setup_processors()
    
    def _setup_processors(self):
        """프로세서 설정"""
        try:
            # OCR 설정 (예: easyocr, tesseract 등)
            # 실제 구현시 필요한 라이브러리 임포트
            self.setup_done = True
            logger.info("MediaProcessor 초기화 완료")
        except Exception as e:
            logger.warning(f"MediaProcessor 초기화 실패: {e}")
    
    def ocr_image(self, image_path: str) -> str:
        """이미지 OCR 처리"""
        if not self.setup_done:
            return ""
        
        try:
            # 실제 OCR 구현
            # 예: easyocr, tesseract 등 사용
            logger.info(f"OCR 처리: {image_path}")
            return "OCR 결과 예시 텍스트"
        except Exception as e:
            logger.error(f"OCR 처리 실패: {e}")
            return ""
    
    def transcribe_video(self, video_path: str) -> str:
        """동영상 음성인식 처리"""
        if not self.setup_done:
            return ""
        
        try:
            # 실제 음성인식 구현
            # 예: whisper, speech_recognition 등 사용
            logger.info(f"음성인식 처리: {video_path}")
            return "음성인식 결과 예시 텍스트"
        except Exception as e:
            logger.error(f"음성인식 처리 실패: {e}")
            return ""


def main():
    """메인 실행 함수"""
    print("=== 뉴스 분석 엔진 ===")
    
    # 미디어 프로세서 초기화
    media_processor = MediaProcessor()
    
    # 분석 엔진 초기화
    analyzer = AnalysisEngine(media_processor)
    
    print(f"지원 언론사: {', '.join(analyzer.get_supported_outlets())}")
    
    while True:
        print("\n=== 메뉴 ===")
        print("1. 단일 기사 분석")
        print("2. 배치 분석 (여러 기사)")
        print("3. 저장된 결과 불러오기")
        print("4. 종합 보고서 생성")
        print("5. 종료")
        
        choice = input("\n선택하세요 (1-5): ").strip()
        
        try:
            if choice == '1':
                # 단일 기사 분석
                url = input("분석할 기사 URL을 입력하세요: ").strip()
                outlet = input("언론사를 입력하세요 (kbs/naver/yonhap): ").strip().lower()
                
                if outlet not in analyzer.get_supported_outlets():
                    print(f"지원하지 않는 언론사입니다. 지원: {analyzer.get_supported_outlets()}")
                    continue
                
                def progress_callback(msg):
                    print(f"  진행상황: {msg}")
                
                result = analyzer.run_single_article_analysis(url, outlet, progress_callback)
                
                print(f"\n=== 분석 결과 ===")
                print(f"제목: {result.title}")
                print(f"본문 길이: {len(result.main_text)}자")
                print(f"이미지: {len(result.image_paths)}개")
                print(f"동영상: {len(result.video_paths)}개")
                print(f"\nAI 분석 결과:\n{result.gemini_summary}")
                
                # 결과 저장 옵션
                save_choice = input("\n결과를 저장하시겠습니까? (y/n): ").strip().lower()
                if save_choice == 'y':
                    filename = analyzer.save_analysis_results([result])
                    print(f"저장 완료: {filename}")
            
            elif choice == '2':
                # 배치 분석
                outlet = input("언론사를 입력하세요 (kbs/naver/yonhap): ").strip().lower()
                max_count = int(input("분석할 기사 수를 입력하세요 (기본값: 5): ").strip() or "5")
                
                if outlet not in analyzer.get_supported_outlets():
                    print(f"지원하지 않는 언론사입니다. 지원: {analyzer.get_supported_outlets()}")
                    continue
                
                def batch_callback(msg):
                    print(f"배치 진행: {msg}")
                
                results = analyzer.run_batch_analysis(outlet, max_count, batch_callback)
                
                print(f"\n=== 배치 분석 완료 ===")
                print(f"성공적으로 분석된 기사: {len(results)}개")
                
                for i, result in enumerate(results, 1):
                    print(f"{i}. {result.title[:50]}...")
                
                # 결과 저장
                if results:
                    filename = analyzer.save_analysis_results(results)
                    print(f"결과 저장 완료: {filename}")
            
            elif choice == '3':
                # 저장된 결과 불러오기
                filename = input("불러올 파일명을 입력하세요: ").strip()
                
                try:
                    results = analyzer.load_analysis_results(filename)
                    print(f"\n=== 불러온 결과 ===")
                    print(f"기사 수: {len(results)}개")
                    
                    for i, result in enumerate(results, 1):
                        print(f"{i}. {result.title}")
                        print(f"   분석 시간: {result.scraped_at}")
                        print(f"   AI 분석: {result.gemini_summary[:100]}...")
                        print()
                        
                except Exception as e:
                    print(f"파일 불러오기 실패: {e}")
            
            elif choice == '4':
                # 종합 보고서 생성
                filename = input("분석 결과 파일명을 입력하세요: ").strip()
                
                try:
                    results = analyzer.load_analysis_results(filename)
                    
                    print("종합 보고서 생성 중...")
                    summary_report = analyzer.generate_summary_report(results)
                    
                    print(f"\n=== 종합 보고서 ===")
                    print(summary_report)
                    
                    # 보고서 저장
                    report_filename = f"summary_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
                    with open(report_filename, 'w', encoding='utf-8') as f:
                        f.write(f"뉴스 분석 종합 보고서\n")
                        f.write(f"생성 시간: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write(f"분석 대상: {len(results)}개 기사\n")
                        f.write("="*50 + "\n\n")
                        f.write(summary_report)
                    
                    print(f"\n종합 보고서 저장: {report_filename}")
                    
                except Exception as e:
                    print(f"종합 보고서 생성 실패: {e}")
            
            elif choice == '5':
                print("프로그램을 종료합니다.")
                break
            
            else:
                print("잘못된 선택입니다. 1-5 사이의 숫자를 입력하세요.")
                
        except KeyboardInterrupt:
            print("\n\n사용자에 의해 중단되었습니다.")
            break
        except Exception as e:
            print(f"오류 발생: {e}")
            continue


if __name__ == "__main__":
    main()