# app.py
from flask import Flask, render_template, request, jsonify, send_from_directory
import threading
import os
import logging
from media_processor import MediaProcessor
from analyzer_engine import AnalysisEngine
from dataclasses import asdict

# ⭐⭐⭐ 대화 히스토리 저장소 추가 ⭐⭐⭐
conversation_history = {}  # {session_id: [{"role": "user", "content": "..."}, ...]}

def get_or_create_session():
    """세션 ID 생성/가져오기"""
    from flask import session
    if 'session_id' not in session:
        import uuid
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

logger = logging.getLogger(__name__)

app = Flask(__name__)
app.config['SEND_FILE_MAX_AGE_DEFAULT'] = 0

app.secret_key = '!@#$MySuP3rS3cRetK3y$%^&'  # ⭐ 세션용

media_processor = MediaProcessor()
analysis_engine = AnalysisEngine(media_processor)

analysis_job = {
    "is_running": False,
    "progress": [],
    "result": None,
    "thread": None
}

def analysis_worker(url, media, thumbnail_url=None, enable_ocr=True, enable_whisper=True):  # ⭐ 파라미터 추가
    def update_status(message):
        analysis_job["progress"].append(message)
        print(message)
    
    try:
        # 분석 전 다운로드 폴더 정리
        for f in os.listdir('downloads'): 
            os.remove(os.path.join('downloads', f))
        
        # ⭐ 옵션 전달
        result_obj = analysis_engine.run_single_article_analysis(
            url, media, update_status, 
            thumbnail_url=thumbnail_url,
            enable_ocr=enable_ocr,          # ⭐ 추가
            enable_whisper=enable_whisper   # ⭐ 추가
        )
        analysis_job["result"] = asdict(result_obj)
    except Exception as e:
        analysis_job["result"] = {"error": str(e)}
        print(f"분석 작업 오류: {e}")
    finally:
        analysis_job["is_running"] = False


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/get-news-list', methods=['POST'])
def get_news_list():
    media = request.json.get('media')
    try:
        articles = analysis_engine.get_latest_news_list(media)
        return jsonify({"articles": articles})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/start-analysis', methods=['POST'])
def start_analysis():
    if analysis_job["is_running"]:
        return jsonify({"error": "이미 분석이 진행 중입니다."}), 400

    url = request.json.get('url')
    media = request.json.get('media')
    thumbnail_url = request.json.get('thumbnail_url')
    enable_ocr = request.json.get('enable_ocr', True)         # ⭐ 추가
    enable_whisper = request.json.get('enable_whisper', True) # ⭐ 추가

    if not url or not media:
        return jsonify({"error": "URL과 언론사 정보가 필요합니다."}), 400

    analysis_job.update({"is_running": True, "progress": [], "result": None})

    # ⭐ 옵션 전달
    thread = threading.Thread(
        target=analysis_worker, 
        args=(url, media, thumbnail_url, enable_ocr, enable_whisper)  # ⭐ 5개 인자
    )
    thread.start()
    analysis_job["thread"] = thread
    
    return jsonify({"message": "분석을 시작했습니다."})

@app.route('/get-status')
def get_status():
    return jsonify({
        "is_running": analysis_job["is_running"],
        "progress": analysis_job["progress"],
        "result": analysis_job["result"]
    })

@app.route('/search-news', methods=['POST'])
def search_news():
    """키워드/날짜로 뉴스 검색"""
    data = request.json
    media = data.get('media', 'kbs')
    query = data.get('query')  # 키워드 (선택)
    # ⭐ 프론트엔드와 파라미터 이름 일치시킴 (카멜케이스)
    start_date = data.get('startDate')  # YYYYMMDD (선택)
    end_date = data.get('endDate')  # YYYYMMDD (선택)
    max_articles = data.get('max_articles', 20)
    
    try:
        # KbsScraper 가져오기
        from analyzer_engine import SCRAPER_MAP
        scraper = SCRAPER_MAP.get(media.lower())
        
        if not scraper:
            return jsonify({"error": f"지원하지 않는 언론사: {media}"}), 400
        
        # 검색 실행
        articles = scraper.search_articles(
            query=query if query else None,
            start_date=start_date if start_date else None,
            end_date=end_date if end_date else None,
            max_articles=max_articles
        )
        
        return jsonify({"articles": articles, "count": len(articles)})
        
    except Exception as e:
        logger.error(f"검색 실패: {e}")
        return jsonify({"error": str(e)}), 500

@app.route('/downloads/<filename>')
def downloaded_file(filename):
    return send_from_directory('downloads', filename)



@app.route('/natural-search', methods=['POST'])
def natural_search():
    """자연어 질문으로 뉴스 검색 및 종합 분석 (개선 버전)"""
    
    data = request.json
    user_query = data.get('query', '').strip()
    outlets = data.get('outlets', ['kbs', 'sbs'])
    enable_ocr = data.get('enable_ocr', False)
    enable_whisper = data.get('enable_whisper', False)

    # ⭐⭐⭐ 프론트엔드에서 날짜 받기 ⭐⭐⭐
    custom_start_date = data.get('start_date')  # YYYYMMDD 또는 None
    custom_end_date = data.get('end_date')      # YYYYMMDD 또는 None

    logger.info(f"사용자 지정 날짜: {custom_start_date} ~ {custom_end_date}")
    
    # ⭐⭐⭐ 새로 추가: 전체 분석 플래그 체크
    analyze_all = data.get('analyze_all', False)
    selected_topic = data.get('selected_topic')
    grouped_articles_data = data.get('grouped_articles')  # 프론트엔드에서 넘어온 데이터
    
    if not user_query:
        return jsonify({"error": "질문을 입력해주세요."}), 400
    
    try:
        # ⭐⭐⭐ Case 1: 전체 주제 종합 분석 (이미 그룹핑된 데이터 활용)
        if analyze_all and grouped_articles_data:
            logger.info(f"전체 주제 종합 분석 시작: {user_query}")
            
            # ⭐⭐⭐ 구조 수정: grouped_articles[topic]['articles']로 접근 ⭐⭐⭐
            all_articles_for_analysis = {}
            for topic, topic_data in grouped_articles_data.items():
                # ⭐ articles 배열 추출
                articles = topic_data.get('articles', []) if isinstance(topic_data, dict) else topic_data
                
                for article in articles:
                    outlet = article.get('outlet', 'unknown')
                    if outlet not in all_articles_for_analysis:
                        all_articles_for_analysis[outlet] = []
                    all_articles_for_analysis[outlet].append(article)
            
            logger.info(f"분석 대상: {sum(len(v) for v in all_articles_for_analysis.values())}개 기사")
            
            # 종합 분석 실행
            analysis_result = analysis_engine.analyze_multiple_articles(
                all_articles_for_analysis,
                user_query,
                enable_ocr=enable_ocr,
                enable_whisper=enable_whisper
            )
            
            return jsonify({
                "success": True,
                "query": user_query,
                "extracted_keywords": ["전체 주제"],
                "analysis": analysis_result
            })
        
        # ⭐⭐⭐ Case 2: 특정 주제만 분석
        if selected_topic and grouped_articles_data:
            logger.info(f"특정 주제 분석: {selected_topic}")
            
            # ⭐⭐⭐ 구조 수정 ⭐⭐⭐
            topic_data = grouped_articles_data.get(selected_topic, {})
            target_articles = topic_data.get('articles', []) if isinstance(topic_data, dict) else topic_data
            
            if not target_articles:
                return jsonify({"error": f"'{selected_topic}' 주제의 기사를 찾을 수 없습니다."}), 404
            
            # outlet별로 재구성
            articles_by_outlet_temp = {}
            for article in target_articles:
                outlet = article.get('outlet', 'unknown')
                if outlet not in articles_by_outlet_temp:
                    articles_by_outlet_temp[outlet] = []
                articles_by_outlet_temp[outlet].append(article)
            
            # 종합 분석 실행
            analysis_result = analysis_engine.analyze_multiple_articles(
                articles_by_outlet_temp,
                user_query,
                enable_ocr=enable_ocr,
                enable_whisper=enable_whisper
            )
            
            return jsonify({
                "success": True,
                "query": f"{user_query} - {selected_topic}",
                "extracted_keywords": [selected_topic],
                "analysis": analysis_result
            })
        
        # ⭐⭐⭐ Case 3: 처음 검색 (기존 로직)
        logger.info(f"자연어 검색 시작: '{user_query}'")
        
        result = analysis_engine.extract_keywords_from_query(user_query)
        
        # ⭐ 반환값 개수에 따라 처리
        if len(result) == 4 and isinstance(result[3], list):  # 너무 모호함
            keywords, needs_grouping, is_too_vague, suggestions = result
            return jsonify({
                "is_too_vague": True,
                "message": f"'{user_query}'는 너무 광범위합니다.",
                "suggestions": suggestions,
                "original_query": user_query
            })
        elif len(result) == 4:  # 날짜 포함된 일반 결과
            keywords, needs_grouping, _, days_ago = result
        else:  # 날짜 없는 결과
            keywords, needs_grouping, _ = result
            days_ago = 30  # 기본값

        # ⭐ 날짜 계산
        from datetime import datetime, timedelta
        end_date = datetime.now().strftime("%Y%m%d")
        start_date = (datetime.now() - timedelta(days=days_ago)).strftime("%Y%m%d")

        logger.info(f"검색 기간: {start_date} ~ {end_date}")

        # ⭐ 광범위한 질문일 때는 여러 키워드로 검색
        if needs_grouping and len(keywords) > 1:
            # "중국인 관련 사건" → ["중국인", "중국", "캄보디아"] 등으로 분리
            search_keywords = [kw for kw in keywords if len(kw) >= 2]
            main_keyword = search_keywords[0] if search_keywords else keywords[0]
        else:
            main_keyword = keywords[0] if keywords else user_query

        # ⭐ 광범위한 질문일 때는 여러 키워드를 OR 조건으로 검색
        articles_by_outlet = {}

        if needs_grouping and len(keywords) > 1:
            # 각 키워드로 검색 후 중복 제거하여 합침
            all_articles_by_outlet = {outlet: [] for outlet in outlets}
            seen_urls = set()
            
            for keyword in keywords[:3]:  # 최대 3개 키워드만
                temp_results = analysis_engine.search_multi_outlet(
                    keyword,
                    outlets=outlets,
                    max_per_outlet=10,
                    start_date=custom_start_date or start_date,
                    end_date=custom_end_date or end_date
                )
                
                # 중복 제거하면서 합치기
                for outlet, articles in temp_results.items():
                    for article in articles:
                        if article['url'] not in seen_urls:
                            seen_urls.add(article['url'])
                            all_articles_by_outlet[outlet].append(article)
            
            articles_by_outlet = all_articles_by_outlet
        else:
            articles_by_outlet = analysis_engine.search_multi_outlet(
                main_keyword,
                outlets=outlets,
                max_per_outlet=30,  # ⭐ 30개로 증가 (KBS 30 + SBS 30 = 최대 60개)
                start_date=custom_start_date or start_date,
                end_date=custom_end_date or end_date
            )
        
        total_articles = sum(len(arts) for arts in articles_by_outlet.values())
        if total_articles == 0:
            return jsonify({
                "error": f"'{user_query}'에 대한 검색 결과가 없습니다."
            }), 404
        
        if needs_grouping:
            grouped = analysis_engine.group_articles_by_topic(
                articles_by_outlet,
                user_query
            )
            
            # ⭐⭐⭐ 중요도 계산 추가 ⭐⭐⭐
            topic_summary = {}
            for topic, topic_data in grouped.items():
                articles = topic_data['articles']
                
                # ⭐ 전체 기사 수 계산
                total_articles_count = sum(len(v['articles']) for v in grouped.values())

                # ⭐ 새 파라미터 추가
                importance_score = analysis_engine.calculate_topic_importance(
                    topic, 
                    articles, 
                    user_query,
                    total_articles_count  # ⭐ 추가
                )
                
                topic_summary[topic] = {
                    'count': len(articles),
                    'importance': importance_score,  # ⭐ 추가
                    'summary': topic_data.get('summary', '')
                }
            
            return jsonify({
                "needs_topic_selection": True,
                "message": f"'{user_query}'에 대해 다음 주제들을 찾았습니다:",
                "topics": topic_summary,  # ⭐ 이제 importance 포함
                "grouped_articles": grouped,
                "total_articles": total_articles,
                "original_query": user_query
            })
        
        # 구체적인 질문이면 바로 분석
        analysis_result = analysis_engine.analyze_multiple_articles(
            articles_by_outlet,
            user_query,
            enable_ocr=enable_ocr,
            enable_whisper=enable_whisper
        )
        
        return jsonify({
            "success": True,
            "query": user_query,
            "extracted_keywords": keywords,
            "analysis": analysis_result
        })
        
    except Exception as e:
        logger.error(f"자연어 검색 실패: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/analyze-single-article', methods=['POST'])
def analyze_single_article():
    """사이드바 뉴스 클릭 시 단일 기사만 분석"""
    
    data = request.json
    url = data.get('url')
    media = data.get('media')
    title = data.get('title')
    thumbnail_url = data.get('thumbnail_url')
    
    if not url or not media:
        return jsonify({"error": "URL과 언론사 정보가 필요합니다."}), 400
    
    try:
        logger.info(f"단일 기사 분석: {title[:30]}...")
        
        # 스크래퍼로 기사 내용 가져오기
        from analyzer_engine import SCRAPER_MAP
        scraper = SCRAPER_MAP.get(media.lower())
        
        if not scraper:
            return jsonify({"error": f"지원하지 않는 언론사: {media}"}), 400
        
        article_data = scraper.scrape_article_content(
            url, 
            thumbnail_url=thumbnail_url,
            enable_whisper=False  # 단일 분석은 빠르게
        )
        
        # Gemini로 간단한 요약 생성
        if analysis_engine.gemini_model:
            summary_prompt = f"""다음 뉴스 기사를 3-4문장으로 요약해주세요:

제목: {article_data.title}
본문: {article_data.main_text[:1500]}

요약:"""
            
            response = analysis_engine.gemini_model.generate_content(summary_prompt)
            summary = response.text.strip()
        else:
            summary = article_data.main_text[:300] + "..."
        
        return jsonify({
            "success": True,
            "title": article_data.title,
            "summary": summary,
            "full_text": article_data.main_text,
            "url": url,
            "images": article_data.image_paths
        })
        
    except Exception as e:
        logger.error(f"단일 기사 분석 실패: {e}")
        return jsonify({"error": str(e)}), 500


@app.route('/ask-followup', methods=['POST'])
def ask_followup():
    data = request.json
    question = data.get('question', '').strip()
    context = data.get('context', {})
    
    # ⭐⭐⭐ 세션 기반 대화 이력 저장 ⭐⭐⭐
    session_id = get_or_create_session()
    
    if session_id not in conversation_history:
        conversation_history[session_id] = []
    
    # 이전 대화 포함하여 프롬프트 생성
    previous_context = "\n".join([
        f"[{msg['role']}]: {msg['content'][:200]}" 
        for msg in conversation_history[session_id][-3:]  # 최근 3개만
    ])
    
    prompt = f"""당신은 뉴스 분석 전문가입니다.

**이전 대화 내역**:
{previous_context if previous_context else "없음 (첫 질문)"}

**현재 분석된 뉴스 내용**:
- 핵심 요약: {context.get('summary', '')}
- 주요 포인트: {chr(10).join(f"  • {p}" for p in context.get('key_points', []))}

**사용자의 새 질문**: "{question}"

---

    **답변 형식** (반드시 아래 구조를 따르세요):

    ### 📌 핵심 답변
    [2-3문장으로 핵심 답변. 기사에 없어도 일반 지식으로 답변 가능]

    ### 📊 관련 통계/배경 (있는 경우만)
    - 통계1: [구체적 수치]
    - 통계2: [구체적 수치]
    [또는] 해당 정보 없음

    ### 📅 시기 정보
    [관련 날짜나 기간 정보]

    ### 🔍 분석 기사에서 확인된 내용
    - [기사에서 직접 언급된 사실들]
    - [없으면: "분석된 기사에서는 이 부분을 다루지 않았습니다"]

    ### 💡 추가로 알아두면 좋은 점
    [전문가적 관점의 보충 설명 또는 주의사항]

    ### 🔗 더 알아보기
    [추가 조사가 필요하면: "이 주제에 대해 더 자세히 조사하시겠습니까?" / 충분하면: 생략]

    ---

    **중요**: 기사에 없는 내용도 **일반적으로 알려진 사실**이라면 답변하되, 출처를 명확히 구분하세요."""
    response = analysis_engine.gemini_model.generate_content(prompt)
    answer = response.text.strip()
    
    # ⭐ 대화 이력에 추가
    conversation_history[session_id].append({"role": "user", "content": question})
    conversation_history[session_id].append({"role": "assistant", "content": answer})
    
    # 너무 길어지면 오래된 것 삭제
    if len(conversation_history[session_id]) > 20:
        conversation_history[session_id] = conversation_history[session_id][-20:]
    
    return jsonify({
        "success": True,
        "question": question,
        "answer": answer,
        "conversation_count": len(conversation_history[session_id])  # ⭐ 디버그용
    })


@app.route('/reset-conversation', methods=['POST'])
def reset_conversation():
    session_id = get_or_create_session()
    if session_id in conversation_history:
        conversation_history[session_id] = []
    return jsonify({"success": True})
  
    
if __name__ == '__main__':
    if not os.path.exists('downloads'): os.makedirs('downloads')
    app.run(debug=True, host='0.0.0.0', port=5001)