"""리포트 생성 서비스 - AI Provider 추상화 적용"""

import os
import uuid
import logging
from typing import Optional
from datetime import datetime
from ..config import get_settings
from ..models.schemas import ReportFormat, ReportResponse
from .ai_provider import get_ai_provider

logger = logging.getLogger(__name__)


class ReportGenerator:
    """분석 결과를 TEXT, HTML, PPTX, Markdown으로 변환"""

    def __init__(self):
        self.settings = get_settings()
        self.output_dir = os.path.join(self.settings.upload_dir, "reports")
        os.makedirs(self.output_dir, exist_ok=True)

    @property
    def provider(self):
        return get_ai_provider()

    async def generate(
        self,
        title: str,
        analysis_results: dict,
        report_format: ReportFormat = ReportFormat.HTML,
        language: str = "ko",
        template: Optional[str] = None,
    ) -> ReportResponse:
        """분석 결과를 기반으로 리포트 생성"""

        if report_format == ReportFormat.HTML:
            return await self._generate_html(title, analysis_results, language)
        elif report_format == ReportFormat.PPTX:
            return await self._generate_pptx(title, analysis_results, language)
        elif report_format == ReportFormat.MARKDOWN:
            return await self._generate_markdown(title, analysis_results, language)
        else:
            return await self._generate_text(title, analysis_results, language)

    async def _generate_html(
        self, title: str, results: dict, language: str
    ) -> ReportResponse:
        """HTML 리포트 생성"""
        report_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

        sections_html = ""
        individual = results.get("individual_results", [])
        for item in individual:
            agent_name = self._get_agent_display_name(item.get("agent_type", ""))
            content = item.get("content", "").replace("\n", "<br>")
            proc_time = item.get("processing_time", 0)
            sections_html += f"""
            <div class="section">
                <div class="section-header">
                    <h2>{agent_name}</h2>
                    <span class="badge">{proc_time}s</span>
                </div>
                <div class="section-content">{content}</div>
            </div>"""

        synthesis = results.get("synthesis", "").replace("\n", "<br>")
        total_time = results.get("total_processing_time", 0)

        html_content = f"""<!DOCTYPE html>
<html lang="{language}">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title} - DeepDive Report</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{
            font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, sans-serif;
            background: #f8f9fa; color: #1a1a2e; line-height: 1.7;
        }}
        .container {{ max-width: 900px; margin: 0 auto; padding: 40px 20px; }}
        .header {{
            background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
            color: white; padding: 48px 40px; border-radius: 16px;
            margin-bottom: 32px;
        }}
        .header h1 {{ font-size: 28px; margin-bottom: 8px; }}
        .header .meta {{ font-size: 14px; opacity: 0.8; }}
        .summary-box {{
            background: linear-gradient(135deg, #e8f4fd 0%, #f0e6ff 100%);
            border-radius: 12px; padding: 32px; margin-bottom: 32px;
            border-left: 4px solid #4361ee;
        }}
        .summary-box h2 {{ color: #4361ee; font-size: 20px; margin-bottom: 16px; }}
        .section {{
            background: white; border-radius: 12px; padding: 32px;
            margin-bottom: 20px; box-shadow: 0 2px 8px rgba(0,0,0,0.06);
        }}
        .section-header {{ display: flex; align-items: center; gap: 12px; margin-bottom: 16px; }}
        .section-header h2 {{ font-size: 18px; color: #16213e; }}
        .badge {{
            background: #4361ee; color: white; padding: 2px 10px;
            border-radius: 20px; font-size: 12px;
        }}
        .section-content {{ color: #444; font-size: 15px; }}
        .footer {{
            text-align: center; padding: 32px; color: #888; font-size: 13px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{title}</h1>
            <div class="meta">
                DeepDive Analysis Report | {timestamp} | 총 분석 시간: {total_time}s
            </div>
        </div>
        <div class="summary-box">
            <h2>종합 분석 결과</h2>
            <div>{synthesis}</div>
        </div>
        {sections_html}
        <div class="footer">
            Powered by DeepDive &mdash; Agentic RAG Document Analysis Service
        </div>
    </div>
</body>
</html>"""

        file_path = os.path.join(self.output_dir, f"report_{report_id}.html")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        return ReportResponse(
            title=title,
            format=ReportFormat.HTML,
            content=html_content,
            download_url=f"/api/reports/download/{os.path.basename(file_path)}",
        )

    async def _generate_pptx(
        self, title: str, results: dict, language: str
    ) -> ReportResponse:
        """PPTX 프레젠테이션 생성"""
        from pptx import Presentation
        from pptx.util import Inches, Pt
        from pptx.dml.color import RGBColor
        from pptx.enum.text import PP_ALIGN

        report_id = str(uuid.uuid4())[:8]
        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

        # 타이틀 슬라이드
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        bg = slide.background
        fill = bg.fill
        fill.solid()
        fill.fore_color.rgb = RGBColor(0x1a, 0x1a, 0x2e)

        txBox = slide.shapes.add_textbox(Inches(1.5), Inches(2.5), Inches(10), Inches(2))
        tf = txBox.text_frame
        p = tf.paragraphs[0]
        p.text = title
        p.font.size = Pt(40)
        p.font.bold = True
        p.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        p.alignment = PP_ALIGN.LEFT

        p2 = tf.add_paragraph()
        p2.text = f"DeepDive Analysis Report | {datetime.now().strftime('%Y-%m-%d')}"
        p2.font.size = Pt(18)
        p2.font.color.rgb = RGBColor(0xAA, 0xBB, 0xCC)
        p2.alignment = PP_ALIGN.LEFT

        # 종합 결과 슬라이드
        synthesis = results.get("synthesis", "")
        slide2 = prs.slides.add_slide(prs.slide_layouts[6])
        txBox2 = slide2.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.5), Inches(1))
        tf2 = txBox2.text_frame
        p_title = tf2.paragraphs[0]
        p_title.text = "종합 분석 결과"
        p_title.font.size = Pt(28)
        p_title.font.bold = True
        p_title.font.color.rgb = RGBColor(0x1a, 0x1a, 0x2e)

        txBox3 = slide2.shapes.add_textbox(Inches(0.8), Inches(1.8), Inches(11.5), Inches(5))
        tf3 = txBox3.text_frame
        tf3.word_wrap = True
        p_content = tf3.paragraphs[0]
        p_content.text = synthesis[:2000]
        p_content.font.size = Pt(14)
        p_content.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

        # 개별 에이전트 결과 슬라이드들
        individual = results.get("individual_results", [])
        for item in individual:
            agent_name = self._get_agent_display_name(item.get("agent_type", ""))
            content = item.get("content", "")

            slide_n = prs.slides.add_slide(prs.slide_layouts[6])
            txTitle = slide_n.shapes.add_textbox(Inches(0.8), Inches(0.5), Inches(11.5), Inches(1))
            tfT = txTitle.text_frame
            pT = tfT.paragraphs[0]
            pT.text = agent_name
            pT.font.size = Pt(24)
            pT.font.bold = True
            pT.font.color.rgb = RGBColor(0x43, 0x61, 0xee)

            txContent = slide_n.shapes.add_textbox(Inches(0.8), Inches(1.6), Inches(11.5), Inches(5.2))
            tfC = txContent.text_frame
            tfC.word_wrap = True
            pC = tfC.paragraphs[0]
            pC.text = content[:2000]
            pC.font.size = Pt(13)
            pC.font.color.rgb = RGBColor(0x33, 0x33, 0x33)

        file_path = os.path.join(self.output_dir, f"report_{report_id}.pptx")
        prs.save(file_path)

        return ReportResponse(
            title=title,
            format=ReportFormat.PPTX,
            download_url=f"/api/reports/download/{os.path.basename(file_path)}",
        )

    async def _generate_markdown(
        self, title: str, results: dict, language: str
    ) -> ReportResponse:
        """Markdown 리포트 생성"""
        report_id = str(uuid.uuid4())[:8]
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")

        md = f"# {title}\n\n"
        md += f"> DeepDive Analysis Report | {timestamp}\n\n"
        md += "---\n\n"

        synthesis = results.get("synthesis", "")
        total_time = results.get("total_processing_time", 0)
        md += f"## 종합 분석 결과\n\n{synthesis}\n\n"
        md += f"*총 분석 시간: {total_time}초*\n\n---\n\n"

        individual = results.get("individual_results", [])
        for item in individual:
            agent_name = self._get_agent_display_name(item.get("agent_type", ""))
            content = item.get("content", "")
            proc_time = item.get("processing_time", 0)
            md += f"## {agent_name} ({proc_time}s)\n\n{content}\n\n---\n\n"

        file_path = os.path.join(self.output_dir, f"report_{report_id}.md")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(md)

        return ReportResponse(
            title=title,
            format=ReportFormat.MARKDOWN,
            content=md,
            download_url=f"/api/reports/download/{os.path.basename(file_path)}",
        )

    async def _generate_text(
        self, title: str, results: dict, language: str
    ) -> ReportResponse:
        """텍스트 리포트 생성"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        text = f"{'='*60}\n{title}\nDeepDive Analysis Report | {timestamp}\n{'='*60}\n\n"

        synthesis = results.get("synthesis", "")
        text += f"[종합 분석 결과]\n{synthesis}\n\n{'─'*60}\n\n"

        individual = results.get("individual_results", [])
        for item in individual:
            agent_name = self._get_agent_display_name(item.get("agent_type", ""))
            content = item.get("content", "")
            text += f"[{agent_name}]\n{content}\n\n{'─'*60}\n\n"

        return ReportResponse(
            title=title,
            format=ReportFormat.TEXT,
            content=text,
        )

    def _get_agent_display_name(self, agent_type: str) -> str:
        names = {
            "summarizer": "요약 분석",
            "analyzer": "심층 분석",
            "comparator": "비교 분석",
            "reporter": "리포트 생성",
            "translator": "번역",
            "fabrix_agent": "FabriX Agent",
        }
        return names.get(agent_type, agent_type)

    async def enhance_with_ai(
        self,
        content: str,
        instruction: str = "이 내용을 더 전문적이고 읽기 좋게 다듬어주세요.",
        model_id: Optional[str] = None,
    ) -> str:
        """AI를 활용하여 리포트 내용 보강 - Provider 자동 전환"""
        try:
            result = await self.provider.chat(
                contents=[f"{instruction}\n\n{content}"],
                system_prompt="당신은 전문적인 문서 편집자입니다. 주어진 내용을 보강하고 다듬어주세요.",
            )
            return result.get("content", content)
        except Exception as e:
            logger.error(f"AI 리포트 보강 실패: {e}")
            return content


# 싱글톤
_report_generator: Optional[ReportGenerator] = None


def get_report_generator() -> ReportGenerator:
    global _report_generator
    if _report_generator is None:
        _report_generator = ReportGenerator()
    return _report_generator
