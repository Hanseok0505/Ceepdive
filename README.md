# DeepDive - Agentic RAG 기반 문서 분석 서비스

Samsung Tech Blog의 DeepDive 서비스 아키텍처를 기반으로 구축된 풀스택 문서 분석 플랫폼입니다.
내부 FabriX AI 플랫폼과 연동하여 RAG 기반 질의응답, 멀티에이전트 분석, 다양한 포맷의 리포트 생성을 지원합니다.

## 아키텍처

```
┌─────────────────────────────────────────────────────┐
│                  React Frontend                      │
│  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌────────┐ │
│  │ 문서관리  │ │ RAG 채팅  │ │멀티에이전트│ │ 리포트 │ │
│  └──────────┘ └──────────┘ └──────────┘ └────────┘ │
└──────────────────────┬──────────────────────────────┘
                       │ REST API
┌──────────────────────┴──────────────────────────────┐
│                  FastAPI Backend                      │
│  ┌──────────────┐  ┌───────────────────┐            │
│  │ FabriX Client │  │ Agent Orchestrator │            │
│  │  (API 연동)   │  │  (병렬 분석 엔진)  │            │
│  └──────┬───────┘  └────────┬──────────┘            │
│  ┌──────┴───────┐  ┌────────┴──────────┐            │
│  │  RAG Service  │  │ Report Generator  │            │
│  │  (검색/채팅)  │  │ (HTML/PPTX/MD)    │            │
│  └──────────────┘  └───────────────────┘            │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│               FabriX AI Platform                     │
│  Chat API | RAG API | Agent API | Knowledge API      │
│  Filter API | Translation API | LLM Serving API      │
└─────────────────────────────────────────────────────┘
```

## 주요 기능

1. **문서 업로드 & RAG 검색**: 문서를 업로드하면 자동으로 임베딩 처리되어 RAG 질의응답에 활용
2. **멀티에이전트 분석**: 요약, 심층분석, 비교분석, 리포트 등 전문 에이전트가 병렬로 문서를 분석하고 결과를 종합
3. **리포트 생성**: 분석 결과를 HTML, PPTX, Markdown, Text 등 다양한 포맷으로 자동 생성

## 빠른 시작

### 1. 환경 설정

```bash
cd backend
cp .env.example .env
# .env 파일에 FabriX API 인증 정보를 입력하세요
```

### 2. 로컬 실행

```bash
# Python 의존성 설치
cd backend
pip install -r requirements.txt

# 서버 실행
uvicorn app.main:app --reload --port 8000
```

브라우저에서 `http://localhost:8000` 접속

### 3. Docker 실행

```bash
docker-compose up --build
```

## API 문서

서버 실행 후 `http://localhost:8000/docs`에서 Swagger UI를 통해 전체 API 문서를 확인할 수 있습니다.

### 주요 엔드포인트

| 엔드포인트 | 설명 |
|---|---|
| `POST /api/documents/upload` | 문서 업로드 |
| `POST /api/chat/` | 일반 채팅 |
| `POST /api/chat/rag` | RAG 기반 질의응답 |
| `POST /api/analysis/multi-agent` | 멀티에이전트 분석 |
| `POST /api/reports/generate` | 리포트 생성 |
| `GET /api/health` | 서비스 상태 확인 |

## 기술 스택

- **Backend**: Python 3.11, FastAPI, httpx, python-pptx
- **Frontend**: React 18, Tailwind CSS (CDN)
- **AI Platform**: Samsung FabriX (Chat, RAG, Agent, Knowledge API)
- **배포**: Docker, Docker Compose

## 프로젝트 구조

```
deepdive-service/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI 앱 진입점
│   │   ├── config.py            # 환경 설정
│   │   ├── models/
│   │   │   └── schemas.py       # Pydantic 데이터 모델
│   │   ├── routers/
│   │   │   ├── documents.py     # 문서 관리 API
│   │   │   ├── chat.py          # 채팅/RAG API
│   │   │   ├── analysis.py      # 분석 API
│   │   │   └── reports.py       # 리포트 생성 API
│   │   └── services/
│   │       ├── fabrix_client.py  # FabriX API 클라이언트
│   │       ├── document_service.py # 문서 관리
│   │       ├── rag_service.py    # RAG 검색/채팅
│   │       ├── agent_orchestrator.py # 멀티에이전트 엔진
│   │       └── report_generator.py   # 리포트 생성
│   ├── requirements.txt
│   └── .env.example
├── frontend/
│   └── index.html               # React SPA
├── Dockerfile
├── docker-compose.yml
└── README.md
```
