"""
dummy_data_generator.py - Generates 8 realistic fictional resumes across PDF, DOCX, and TXT.
Author: Gaurang Agarwal
---------------------------------------------------------------------------------------------
Includes deliberate assessment stress tests:
- resume_john_doe.pdf: 2-page PDF (tests multi-page PDF extraction & page_count == 2)
- resume_alice_smith.docx: DOCX with header, footer, and skills table with merged cells
- resume_bob_williams.txt: Plain-text Frontend resume WITHOUT Python (negative control)
- resume_carol_davis.pdf: PDF DevOps/SRE resume with Kubernetes & Python
- resume_david_miller.docx: DOCX Full-Stack Python/Django resume
- resume_eva_green.pdf: PDF Data Analyst resume
- resume_frank_moore.txt: TXT Backend Go/Python resume
- resume_grace_hopper.docx: DOCX Systems Architect with C++ and .NET (tests regex escaping)

All names, companies, and contact details use synthetic/example domains.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from docx import Document
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

RESUMES_DIR = Path(__file__).resolve().parent / "resumes"
RESUMES_DIR.mkdir(parents=True, exist_ok=True)

# Ground-truth manifest used by automated tests to verify real tool accuracy
GROUND_TRUTH_MANIFEST: Dict[str, Dict[str, Any]] = {
    "resume_john_doe.pdf": {
        "format": ".pdf",
        "expected_pages": 2,
        "expected_python_match": True,
        "expected_skills": ["Python", "FastAPI", "PostgreSQL", "AWS", "Docker"],
        "expected_search_counts": {"Python": 9, "AWS": 4},
    },
    "resume_alice_smith.docx": {
        "format": ".docx",
        "expected_python_match": True,
        "expected_skills": ["Python", "PyTorch", "TensorFlow", "FastAPI"],
        "expected_search_counts": {"Python": 4},
    },
    "resume_bob_williams.txt": {
        "format": ".txt",
        "expected_python_match": False,
        "expected_skills": ["React", "TypeScript", "Next.js"],
        "expected_search_counts": {"Python": 0},
    },
    "resume_carol_davis.pdf": {
        "format": ".pdf",
        "expected_pages": 1,
        "expected_python_match": True,
        "expected_skills": ["Kubernetes", "Terraform", "Python", "AWS"],
        "expected_search_counts": {"Python": 3},
    },
    "resume_david_miller.docx": {
        "format": ".docx",
        "expected_python_match": True,
        "expected_skills": ["Python", "Django", "Vue.js", "PostgreSQL"],
        "expected_search_counts": {"Python": 3},
    },
    "resume_eva_green.pdf": {
        "format": ".pdf",
        "expected_pages": 1,
        "expected_python_match": False,
        "expected_skills": ["SQL", "Tableau", "Snowflake", "PowerBI"],
        "expected_search_counts": {"Python": 0},
    },
    "resume_frank_moore.txt": {
        "format": ".txt",
        "expected_python_match": True,
        "expected_skills": ["Go", "Python", "gRPC", "Redis"],
        "expected_search_counts": {"Python": 3},
    },
    "resume_grace_hopper.docx": {
        "format": ".docx",
        "expected_python_match": True,
        "expected_skills": ["Python", "C++", ".NET", "Distributed Systems"],
        "expected_search_counts": {"Python": 4, "C++": 3, ".NET": 3},
    },
}


def create_pdf_resume(
    filepath: Path,
    name: str,
    title: str,
    summary: str,
    skills: List[str],
    experience: List[Dict[str, Any]],
    education: str = "",
    certifications: List[str] | None = None,
) -> None:
    """Creates a clean PDF resume using ReportLab (supports automatic multi-page flow)."""
    c = canvas.Canvas(str(filepath), pagesize=letter)
    width, height = letter

    def draw_header(y_start: float) -> float:
        c.setFont("Helvetica-Bold", 18)
        c.setFillColor(colors.HexColor("#1A365D"))
        c.drawString(50, y_start, name)

        c.setFont("Helvetica-Bold", 12)
        c.setFillColor(colors.HexColor("#2B6CB0"))
        c.drawString(50, y_start - 20, title)

        c.setFont("Helvetica", 9)
        c.setFillColor(colors.HexColor("#4A5568"))
        slug = name.lower().replace(" ", ".")
        c.drawString(50, y_start - 35, f"Email: {slug}@example.com | Location: San Francisco, CA")

        c.setStrokeColor(colors.HexColor("#CBD5E0"))
        c.setLineWidth(1)
        c.line(50, y_start - 45, width - 50, y_start - 45)
        return y_start - 70

    def ensure_space(curr_y: float, needed: float = 70) -> float:
        if curr_y < needed:
            c.showPage()
            c.setFont("Helvetica", 10)
            c.setFillColor(colors.HexColor("#1A202C"))
            return height - 60
        return curr_y

    y = draw_header(height - 50)

    # Summary
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#2D3748"))
    c.drawString(50, y, "Professional Summary")
    y -= 18

    c.setFont("Helvetica", 10)
    c.setFillColor(colors.HexColor("#1A202C"))
    for line in summary.split("\n"):
        c.drawString(50, y, line)
        y -= 14

    y -= 10

    # Skills
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#2D3748"))
    c.drawString(50, y, "Core Technical Skills")
    y -= 18

    c.setFont("Helvetica", 10)
    c.setFillColor(colors.HexColor("#1A202C"))
    c.drawString(50, y, ", ".join(skills))
    y -= 24

    # Experience
    c.setFont("Helvetica-Bold", 12)
    c.setFillColor(colors.HexColor("#2D3748"))
    c.drawString(50, y, "Professional Experience")
    y -= 20

    for exp in experience:
        y = ensure_space(y, 90)
        c.setFont("Helvetica-Bold", 10)
        c.setFillColor(colors.HexColor("#1A202C"))
        c.drawString(50, y, f"{exp['role']} - {exp['company']} ({exp['period']})")
        y -= 15
        c.setFont("Helvetica", 9)
        for bullet in exp["bullets"]:
            y = ensure_space(y, 60)
            c.drawString(65, y, f"- {bullet}")
            y -= 14
        y -= 10

    # Education & Certifications (drives realistic page 2 on longer resumes)
    if education or certifications:
        if y > 220 and len(experience) >= 3:
            # Force clean page 2 section for multi-page resume test
            c.showPage()
            y = height - 60
        else:
            y = ensure_space(y, 100)

        if education:
            c.setFont("Helvetica-Bold", 12)
            c.setFillColor(colors.HexColor("#2D3748"))
            c.drawString(50, y, "Education & Publications")
            y -= 18
            c.setFont("Helvetica", 10)
            c.setFillColor(colors.HexColor("#1A202C"))
            for line in education.split("\n"):
                c.drawString(50, y, line)
                y -= 14
            y -= 10

        if certifications:
            c.setFont("Helvetica-Bold", 12)
            c.setFillColor(colors.HexColor("#2D3748"))
            c.drawString(50, y, "Certifications & Leadership")
            y -= 18
            c.setFont("Helvetica", 9)
            c.setFillColor(colors.HexColor("#1A202C"))
            for cert in certifications:
                c.drawString(65, y, f"- {cert}")
                y -= 14

    c.save()
    print(f"Generated PDF: {filepath.name}")


def create_docx_resume(
    filepath: Path,
    name: str,
    title: str,
    summary: str,
    skills: List[str],
    experience: List[Dict[str, Any]],
    include_header_footer: bool = False,
) -> None:
    """Creates a Word (.docx) resume with optional header/footer and merged-cell skills table."""
    doc = Document()
    slug = name.lower().replace(" ", ".")

    if include_header_footer:
        section = doc.sections[0]
        section.header.paragraphs[0].text = f"{name} | {slug}@example.com | Portfolio: example.com/{slug}"
        section.footer.paragraphs[0].text = "Confidential Candidate Profile - Fictional Sample Resume"

    doc.add_heading(name, level=0)
    p_title = doc.add_paragraph()
    p_title.add_run(f"{title}\n").bold = True
    p_title.add_run(f"Email: {slug}@example.com | Phone: +1-555-0199")

    doc.add_heading("Professional Summary", level=1)
    doc.add_paragraph(summary)

    # Skills table with optional merged banner row to test merged-cell deduplication
    doc.add_heading("Technical Expertise Grid", level=1)
    table = doc.add_table(rows=1, cols=2)
    banner_cells = table.rows[0].cells
    banner_cells[0].merge(banner_cells[1])
    banner_cells[0].text = "Verified Technical Skills Matrix"

    hdr_cells = table.add_row().cells
    hdr_cells[0].text = "Category"
    hdr_cells[1].text = "Technologies"

    half = len(skills) // 2
    row1 = table.add_row().cells
    row1[0].text = "Primary Stack"
    row1[1].text = ", ".join(skills[:half])

    row2 = table.add_row().cells
    row2[0].text = "Tools & Infrastructure"
    row2[1].text = ", ".join(skills[half:])

    doc.add_heading("Work Experience", level=1)
    for exp in experience:
        p_exp = doc.add_paragraph()
        p_exp.add_run(f"{exp['role']} - {exp['company']} ").bold = True
        p_exp.add_run(f"({exp['period']})").italic = True
        for bullet in exp["bullets"]:
            doc.add_paragraph(bullet, style="List Bullet")

    doc.save(str(filepath))
    print(f"Generated DOCX: {filepath.name}")


def create_txt_resume(
    filepath: Path,
    name: str,
    title: str,
    summary: str,
    skills: List[str],
    experience: List[Dict[str, Any]],
) -> None:
    """Creates a plain text resume (.txt)."""
    slug = name.lower().replace(" ", ".")
    lines = [
        "=" * 60,
        f"{name.upper()} - {title}",
        f"Email: {slug}@example.com | Location: Remote / USA",
        "=" * 60,
        "",
        "PROFESSIONAL SUMMARY:",
        summary,
        "",
        "CORE TECHNICAL SKILLS:",
        ", ".join(skills),
        "",
        "WORK EXPERIENCE:",
    ]
    for exp in experience:
        lines.append(f"\n* {exp['role']} | {exp['company']} ({exp['period']})")
        for bullet in exp["bullets"]:
            lines.append(f"  - {bullet}")

    with open(filepath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Generated TXT: {filepath.name}")


def generate_all() -> None:
    # 1. John Doe (2-page PDF - Senior Python & Cloud Architect)
    create_pdf_resume(
        RESUMES_DIR / "resume_john_doe.pdf",
        name="John Doe",
        title="Lead Python & Cloud Architect",
        summary=(
            "Senior Software Engineer with 8+ years of Python\n"
            "experience developing high-scale distributed microservices.\n"
            "Expert in FastAPI, distributed caching, PostgreSQL, Docker, and AWS architecture."
        ),
        skills=["Python", "FastAPI", "Django", "PostgreSQL", "Docker", "AWS", "Redis", "Celery", "Kafka"],
        experience=[
            {
                "role": "Principal Python Engineer",
                "company": "Nexus Cloud Technologies",
                "period": "2021 - Present",
                "bullets": [
                    "Architected high-throughput Python REST APIs handling 150M+ requests daily with 99.99% uptime.",
                    "Led database indexing and asynchronous query optimization using PostgreSQL and asyncpg.",
                    "Automated multi-region AWS cloud deployments with Docker containers and Terraform.",
                ],
            },
            {
                "role": "Senior Python Developer",
                "company": "DataStream Solutions",
                "period": "2018 - 2021",
                "bullets": [
                    "Engineered distributed web workers using Celery and Redis to process millions of ETL jobs.",
                    "Refactored legacy monolith into modular Python microservices with automated pytest suites.",
                ],
            },
            {
                "role": "Backend Software Engineer",
                "company": "MetricWave Systems",
                "period": "2016 - 2018",
                "bullets": [
                    "Built telemetry ingestion services in Python and Tornado processing 40k events/sec.",
                    "Designed schema migrations and zero-downtime blue/green release pipelines.",
                ],
            },
        ],
        education=(
            "M.S. in Computer Science - Pacific Institute of Technology (2016)\n"
            "B.S. in Software Engineering - State Technical University (2014)"
        ),
        certifications=[
            "AWS Certified Solutions Architect - Professional",
            "Certified Kubernetes Application Developer (CKAD)",
            "Speaker at PyData Cloud Summit: Scaling Async Python APIs",
        ],
    )

    # 2. Alice Smith (DOCX with header, footer & merged table cells - ML Engineer)
    create_docx_resume(
        RESUMES_DIR / "resume_alice_smith.docx",
        name="Alice Smith",
        title="Senior Machine Learning & AI Engineer",
        summary=(
            "Data Scientist and Machine Learning Engineer with 6 years of Python experience "
            "building deep learning models, NLP pipelines, and production inference engines."
        ),
        skills=["Python", "PyTorch", "TensorFlow", "Pandas", "Scikit-Learn", "HuggingFace", "FastAPI", "Docker"],
        experience=[
            {
                "role": "Staff ML Engineer",
                "company": "Cognitive AI Labs",
                "period": "2022 - Present",
                "bullets": [
                    "Trained and fine-tuned Transformer-based LLMs using Python and PyTorch for document summarization.",
                    "Reduced model inference latency by 45% using ONNX Runtime and containerized FastAPI pipelines.",
                    "Developed automated ML feature pipelines using Pandas, NumPy, and Apache Spark.",
                ],
            },
            {
                "role": "Machine Learning Engineer",
                "company": "VisionTech Inc",
                "period": "2019 - 2022",
                "bullets": [
                    "Built classification and clustering algorithms using Python, Scikit-Learn, and XGBoost.",
                    "Authored automated unit tests with pytest to validate dataset distributions and data drift.",
                ],
            },
        ],
        include_header_footer=True,
    )

    # 3. Bob Williams (TXT - Frontend Engineer, NO Python)
    create_txt_resume(
        RESUMES_DIR / "resume_bob_williams.txt",
        name="Bob Williams",
        title="Senior Frontend Developer",
        summary=(
            "Passionate Frontend Web Developer with 7 years of specialized focus on React, TypeScript, "
            "Next.js, and modern user interfaces. Dedicated to accessibility and responsive design."
        ),
        skills=["React", "TypeScript", "Next.js", "JavaScript", "HTML5", "CSS3", "Tailwind CSS", "Redux", "GraphQL"],
        experience=[
            {
                "role": "Lead Frontend Architect",
                "company": "PixelCraft Studios",
                "period": "2021 - Present",
                "bullets": [
                    "Engineered modern Next.js 14 web applications with server-side rendering and static optimization.",
                    "Established component design systems in TypeScript and Tailwind CSS utilized by 40+ engineers.",
                    "Improved Core Web Vitals resulting in 30% reduction in bounce rate across key landing pages.",
                ],
            },
            {
                "role": "UI/UX Frontend Engineer",
                "company": "WebFlow Dynamics",
                "period": "2017 - 2021",
                "bullets": [
                    "Migrated legacy client portals from AngularJS to React and Redux Toolkit.",
                    "Implemented responsive layouts and automated end-to-end testing with Cypress.",
                ],
            },
        ],
    )

    # 4. Carol Davis (PDF - DevOps & SRE)
    create_pdf_resume(
        RESUMES_DIR / "resume_carol_davis.pdf",
        name="Carol Davis",
        title="Staff Site Reliability & DevOps Engineer",
        summary=(
            "DevOps Engineer with 6+ years automating cloud infrastructure and CI/CD pipelines.\n"
            "Strong Python scripting background for infrastructure automation and Kubernetes orchestration."
        ),
        skills=["Kubernetes", "Docker", "Terraform", "Python", "AWS", "Prometheus", "Grafana", "Helm"],
        experience=[
            {
                "role": "Senior SRE Engineer",
                "company": "CloudNative Systems",
                "period": "2020 - Present",
                "bullets": [
                    "Engineered production Kubernetes clusters spanning 500+ microservices on AWS EKS.",
                    "Wrote automated Python scripts for failover, disaster recovery, and log auditing.",
                    "Designed zero-downtime blue/green deployment pipelines with Helm and ArgoCD.",
                ],
            }
        ],
    )

    # 5. David Miller (DOCX - Fullstack Engineer)
    create_docx_resume(
        RESUMES_DIR / "resume_david_miller.docx",
        name="David Miller",
        title="Full Stack Software Developer",
        summary=(
            "Full Stack Developer with 5 years of professional experience building web applications "
            "with Python Django backends and modern Vue.js / React frontends."
        ),
        skills=["Python", "Django", "Vue.js", "React", "PostgreSQL", "REST APIs", "Docker", "Redis"],
        experience=[
            {
                "role": "Full Stack Developer",
                "company": "SaaS Platform Co",
                "period": "2021 - Present",
                "bullets": [
                    "Developed multi-tenant enterprise web portal using Python Django and PostgreSQL.",
                    "Created interactive single-page dashboards using Vue.js, Pinia, and Tailwind CSS.",
                    "Constructed secure JWT-based authentication and role-based permissions.",
                ],
            }
        ],
    )

    # 6. Eva Green (PDF - Data Analyst, NO Python so match distribution is cleaner & varied)
    create_pdf_resume(
        RESUMES_DIR / "resume_eva_green.pdf",
        name="Eva Green",
        title="Lead Business Intelligence & Data Analyst",
        summary=(
            "Analytical Data Specialist with 5 years experience leveraging SQL and Snowflake for business insights.\n"
            "Expert in Tableau dashboarding, executive reporting, statistical modeling, and PowerBI pipelines."
        ),
        skills=["SQL", "Tableau", "PowerBI", "Excel", "Data Modeling", "ETL", "Snowflake", "Looker"],
        experience=[
            {
                "role": "Senior Data Analyst",
                "company": "Fintech Insights Global",
                "period": "2020 - Present",
                "bullets": [
                    "Analyzed customer retention and churn dynamics using SQL queries across Snowflake data warehouses.",
                    "Built automated dbt transformation models to feed executive KPI dashboards in Tableau.",
                    "Conducted A/B testing statistical analyses that boosted user conversion by 18%.",
                ],
            }
        ],
    )

    # 7. Frank Moore (TXT - Backend Go / Python Engineer)
    create_txt_resume(
        RESUMES_DIR / "resume_frank_moore.txt",
        name="Frank Moore",
        title="Backend Software Engineer",
        summary=(
            "Backend developer specializing in distributed microservices, network protocols, and high concurrency. "
            "Strong proficiency in Go and Python with focus on low-latency data access."
        ),
        skills=["Go", "Python", "gRPC", "Redis", "PostgreSQL", "Docker", "Kafka", "Linux"],
        experience=[
            {
                "role": "Backend Engineer",
                "company": "HyperScale Networks",
                "period": "2021 - Present",
                "bullets": [
                    "Implemented low-latency gRPC services in Go and Python microservices for payment routing.",
                    "Configured Redis caching strategies that cut database read pressure by 60%.",
                ],
            }
        ],
    )

    # 8. Grace Hopper (DOCX - Systems Architect with C++ and .NET)
    create_docx_resume(
        RESUMES_DIR / "resume_grace_hopper.docx",
        name="Grace Hopper",
        title="Principal Systems Architect",
        summary=(
            "Veteran Software Architect with 12+ years designing distributed systems, event brokers, "
            "and high-performance backend platforms in Python, C++, and .NET."
        ),
        skills=["Python", "C++", ".NET", "System Architecture", "Distributed Systems", "PostgreSQL", "Linux"],
        experience=[
            {
                "role": "Principal Architect",
                "company": "Apex Enterprise Systems",
                "period": "2018 - Present",
                "bullets": [
                    "Defined enterprise-wide software architecture guidelines across C++, .NET, and Python services.",
                    "Spearheaded adoption of Python asynchronous programming (asyncio) across core backend services.",
                ],
            }
        ],
    )

    print(f"\nSuccessfully generated 8 fictional sample resumes in: {RESUMES_DIR}")


if __name__ == "__main__":
    generate_all()
