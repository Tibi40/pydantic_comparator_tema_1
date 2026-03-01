import streamlit as st
import instructor
from groq import Groq
from pydantic import BaseModel, model_validator
from typing import Literal
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import os

load_dotenv()

# ============================================================
# NIVEL 1: MODELE PYDANTIC - Structured Output
# ============================================================

class SalaryRange(BaseModel):
    min: int
    max: int
    currency: str = "RON"

class Location(BaseModel):
    city: str
    country: str
    is_remote: bool

class RedFlag(BaseModel):
    description: str
    severity: Literal["low", "medium", "high"]
    category: Literal["toxicity", "vague", "unrealistic"]

class RawExtraction(BaseModel):
    """OUTPUT Agent 1 - doar fapte brute din job posting"""
    job_title: str
    company: str
    tech_stack: list[str]
    salary: SalaryRange | None = None
    location: Location | None = None
    benefits: list[str]
    requirements: list[str]
    red_flags: list[RedFlag]

    @model_validator(mode='after')
    def check_remote_location_consistency(self):
        """
        Validator cross-field:
        Daca job-ul e marcat remote dar cere prezenta la birou -> red flag automat
        """
        if self.location and self.location.is_remote:
            office_keywords = ["birou", "office", "on-site", "prezenta", "sediu", "headquarters"]
            req_text = " ".join(self.requirements).lower()
            if any(kw in req_text for kw in office_keywords):
                self.red_flags.append(RedFlag(
                    description="Job marcat ca remote dar cere prezenta fizica la birou in cerinte",
                    severity="medium",
                    category="vague"
                ))
        return self

class StrategicAdvice(BaseModel):
    """OUTPUT Agent 2 - sfaturi strategice pentru candidat"""
    market_fit_score: int
    market_fit_explanation: str
    salary_negotiation_tips: list[str]
    interview_questions_to_ask: list[str]
    key_strengths_of_offer: list[str]
    overall_recommendation: Literal["apply", "apply_with_caution", "avoid"]
    recommendation_reason: str

class ValidationResult(BaseModel):
    """OUTPUT Agent 3 (Bonus) - verificare consistenta date"""
    is_consistent: bool
    inconsistencies: list[str]
    confidence_score: int

# ============================================================
# NIVEL 2: SISTEM MULTI-AGENT
# ============================================================

def get_groq_client():
    """Initializeaza clientul Groq cu instructor pentru Structured Output"""
    # Incearca mai intai din Streamlit Secrets (pentru cloud deploy)
    # Apoi din .env (pentru local)
    api_key = ""
    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY", "")

    if not api_key:
        st.error("❌ Lipseste GROQ_API_KEY! Adauga-l in fisierul .env sau in Streamlit Secrets.")
        st.stop()

    return instructor.from_groq(Groq(api_key=api_key))


def scrape_job_url(url: str) -> str:
    """Scrapeaza textul unui job posting de la URL"""
    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.content, "html.parser")

        # Elimina taguri inutile
        for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        # Limiteaza la 3000 caractere pentru a nu depasi contextul LLM
        return text[:3000]
    except Exception as e:
        return f"Eroare la scraping: {str(e)}"


def agent_1_extractor(job_text: str) -> RawExtraction:
    """
    AGENT 1: 'The Extractor'
    - Model: llama-3.3-70b-versatile
    - Temperatura: 0.0 (maxim determinism, fara creativitate)
    - Rol: Extrage DOAR fapte brute, fara opinii
    """
    client = get_groq_client()

    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        response_model=RawExtraction,
        messages=[
            {
                "role": "system",
                "content": (
                    "Esti un extractor precis de date structurate. "
                    "Extrage DOAR fapte din textul job-ului. "
                    "Nu interpreta, nu adauga opinii — doar date brute obiective. "
                    "Daca salariul nu e mentionat, pune null. "
                    "Identifica red flags reale din limbajul anuntului."
                )
            },
            {
                "role": "user",
                "content": f"Extrage toate datele din acest job posting:\n\n{job_text}"
            }
        ]
    )


def agent_3_validator(job_text: str, extraction: RawExtraction) -> ValidationResult:
    """
    AGENT 3 (BONUS): 'The Validator'
    - Model: llama-3.3-70b-versatile
    - Temperatura: 0.0
    - Rol: Fact-checking — verifica daca extractia corespunde textului original
    - Se executa INAINTE de Agent 2
    """
    client = get_groq_client()

    return client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        response_model=ValidationResult,
        messages=[
            {
                "role": "system",
                "content": (
                    "Esti un fact-checker. "
                    "Compara extractia cu textul original si identifica orice inconsistenta. "
                    "Verifica daca titlul, compania, tech stack-ul si cerintele sunt corecte."
                )
            },
            {
                "role": "user",
                "content": (
                    f"TEXT ORIGINAL:\n{job_text}\n\n"
                    f"EXTRACTIE:\n{extraction.model_dump_json(indent=2)}\n\n"
                    "Verifica consistenta si raporteaza orice date incorecte sau lipsa."
                )
            }
        ]
    )


def agent_2_counselor(extraction: RawExtraction) -> StrategicAdvice:
    """
    AGENT 2: 'The Counselor'
    - Model: mixtral-8x7b-32768
    - Temperatura: 0.7 (creativitate si empatie)
    - Rol: Genereaza sfaturi strategice pe baza faptelor extrase de Agent 1
    - INPUT: Output-ul validat al Agent 1
    """
    client = get_groq_client()

    return client.chat.completions.create(
        model="mixtral-8x7b-32768",
        temperature=0.7,
        response_model=StrategicAdvice,
        messages=[
            {
                "role": "system",
                "content": (
                    "Esti un career counselor senior cu experienta pe piata IT din Romania. "
                    "Dai sfaturi empatice, practice si strategice. "
                    "Esti familiarizat cu salariile si conditiile de piata din 2025. "
                    "Ajuti candidatii sa ia decizii informate despre job-uri."
                )
            },
            {
                "role": "user",
                "content": (
                    f"Pe baza acestor date extrase dintr-un job posting, "
                    f"ofera sfaturi strategice complete:\n\n"
                    f"{extraction.model_dump_json(indent=2)}"
                )
            }
        ]
    )

# ============================================================
# INTERFATA STREAMLIT
# ============================================================

def severity_icon(severity: str) -> str:
    return {"low": "🟡", "medium": "🟠", "high": "🔴"}.get(severity, "⚪")

def category_label(category: str) -> str:
    return {
        "toxicity": "☠️ Toxicitate",
        "vague": "🌫️ Formulare Vaga",
        "unrealistic": "🚀 Cerinte Nerealisite"
    }.get(category, category)


def main():
    st.set_page_config(
        page_title="pydantic_comparator_tema_1",
        page_icon="🎯",
        layout="wide"
    )

    st.title("🎯 pydantic_comparator_tema_1")
    st.markdown("### Sistem Multi-Agent pentru Analiza Job-urilor | Nivel 1 + 2 + Bonus")
    st.divider()

    # ---- INPUT ----
    col1, col2 = st.columns([4, 1])
    with col1:
        job_url = st.text_input(
            "🔗 URL Job Posting",
            placeholder="https://www.linkedin.com/jobs/view/...",
            help="LinkedIn, BestJobs, eJobs, Hipo etc."
        )
    with col2:
        analyze_btn = st.button("🚀 Analizează", type="primary", use_container_width=True)

    with st.expander("📝 Alternativ: Introdu textul job-ului direct (dacă URL-ul nu funcționează)"):
        job_text_direct = st.text_area(
            "Text job posting",
            height=200,
            placeholder="Copiaza si lipeste textul complet al job-ului aici..."
        )

    # ---- PIPELINE ----
    if analyze_btn:
        if not job_url and not job_text_direct:
            st.warning("⚠️ Introdu un URL sau textul job-ului!")
            return

        with st.status("🔄 Pipeline Multi-Agent rulează...", expanded=True) as status:

            # STEP 0: Obtine textul
            st.write("📥 **Step 0:** Obtin textul job-ului...")
            if job_url:
                job_text = scrape_job_url(job_url)
                if "Eroare" in job_text or len(job_text) < 100:
                    st.error("❌ Nu am putut accesa URL-ul. Încearcă să copiezi textul direct în câmpul de mai jos.")
                    status.update(state="error")
                    return
            else:
                job_text = job_text_direct

            st.write(f"✅ Text obtinut ({len(job_text)} caractere)")

            # STEP 1: Agent 1 - Extractor
            st.write("🤖 **Step 1 — Agent 1 'The Extractor'** (llama-3.3-70b | temp=0.0)...")
            try:
                extraction = agent_1_extractor(job_text)
                st.write("✅ Extractie bruta completa!")
            except Exception as e:
                st.error(f"❌ Agent 1 a esuat: {e}")
                status.update(state="error")
                return

            # STEP 2: Agent 3 - Validator (ruleaza INAINTE de Counselor)
            st.write("🔍 **Step 2 — Agent 3 'The Validator'** (fact-checking | temp=0.0)...")
            try:
                validation = agent_3_validator(job_text, extraction)
                st.write("✅ Validare completa!")
            except Exception as e:
                st.warning(f"⚠️ Validatorul a intampinat o eroare: {e}")
                validation = None

            # STEP 3: Agent 2 - Counselor
            st.write("🧠 **Step 3 — Agent 2 'The Counselor'** (mixtral-8x7b | temp=0.7)...")
            try:
                advice = agent_2_counselor(extraction)
                st.write("✅ Sfaturi strategice generate!")
            except Exception as e:
                st.error(f"❌ Agent 2 a esuat: {e}")
                status.update(state="error")
                return

            status.update(label="✅ Pipeline complet! Rezultatele sunt mai jos.", state="complete")

        # ---- REZULTATE ----
        st.divider()
        st.header(f"📋 {extraction.job_title} @ {extraction.company}")

        tab1, tab2, tab3, tab4 = st.tabs([
            "📊 Date Extrase",
            "🧠 Sfaturi Strategice",
            "⚠️ Red Flags",
            "🔍 Validare"
        ])

        # TAB 1: Date Extrase
        with tab1:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("📍 Locație")
                if extraction.location:
                    loc = extraction.location
                    st.write(f"**Oraș:** {loc.city}")
                    st.write(f"**Țară:** {loc.country}")
                    st.write(f"**Remote:** {'✅ Da' if loc.is_remote else '❌ Nu'}")
                else:
                    st.write("Nespecificată")

                st.subheader("💰 Salariu")
                if extraction.salary:
                    s = extraction.salary
                    st.write(f"**Range:** {s.min:,} – {s.max:,} {s.currency}")
                else:
                    st.warning("⚠️ Salariul nu este specificat în anunț!")

            with col2:
                st.subheader("🛠️ Tech Stack")
                if extraction.tech_stack:
                    cols = st.columns(3)
                    for i, tech in enumerate(extraction.tech_stack):
                        cols[i % 3].markdown(f"`{tech}`")
                else:
                    st.write("Nespecificat")

                st.subheader("🎁 Beneficii")
                for b in extraction.benefits:
                    st.write(f"• {b}")

            st.subheader("📋 Cerințe")
            for r in extraction.requirements:
                st.write(f"• {r}")

        # TAB 2: Sfaturi Strategice
        with tab2:
            score = advice.market_fit_score
            col1, col2, col3 = st.columns(3)
            col1.metric("🎯 Scor Piață", f"{score}/10")
            col2.metric("📊 Recomandare", advice.overall_recommendation.replace("_", " ").upper())

            st.progress(score / 10)
            st.write(f"**Explicație scor:** {advice.market_fit_explanation}")
            st.divider()

            rec_map = {
                "apply": ("✅ APLICĂ!", "success"),
                "apply_with_caution": ("⚠️ APLICĂ CU PRECAUȚIE", "warning"),
                "avoid": ("❌ EVITĂ ACEST JOB", "error")
            }
            label, style = rec_map.get(advice.overall_recommendation, ("❓", "info"))

            if style == "success":
                st.success(f"**{label}**\n\n{advice.recommendation_reason}")
            elif style == "warning":
                st.warning(f"**{label}**\n\n{advice.recommendation_reason}")
            else:
                st.error(f"**{label}**\n\n{advice.recommendation_reason}")

            col1, col2 = st.columns(2)
            with col1:
                st.subheader("❓ Întrebări de Pus la Interviu")
                for q in advice.interview_questions_to_ask:
                    st.write(f"• {q}")

                st.subheader("💪 Puncte Forte ale Ofertei")
                for s in advice.key_strengths_of_offer:
                    st.write(f"✅ {s}")

            with col2:
                st.subheader("💰 Sfaturi Negociere Salariu")
                for tip in advice.salary_negotiation_tips:
                    st.write(f"💡 {tip}")

        # TAB 3: Red Flags
        with tab3:
            if extraction.red_flags:
                st.subheader(f"⚠️ {len(extraction.red_flags)} Red Flag(s) Identificate")
                for flag in extraction.red_flags:
                    with st.expander(
                        f"{severity_icon(flag.severity)} [{flag.severity.upper()}] {flag.description[:70]}"
                    ):
                        st.write(f"**Descriere completă:** {flag.description}")
                        st.write(f"**Severitate:** {severity_icon(flag.severity)} `{flag.severity}`")
                        st.write(f"**Categorie:** {category_label(flag.category)}")
            else:
                st.success("✅ Nu au fost identificate red flags în acest anunț!")

        # TAB 4: Validare
        with tab4:
            if validation:
                st.metric("📊 Confidence Score", f"{validation.confidence_score}/10")
                if validation.is_consistent:
                    st.success("✅ Datele extrase sunt consistente cu textul original!")
                else:
                    st.warning("⚠️ Au fost găsite inconsistențe între extracție și textul original:")
                    for inc in validation.inconsistencies:
                        st.write(f"• {inc}")
            else:
                st.info("ℹ️ Validarea automată nu a putut fi efectuată.")


if __name__ == "__main__":
    main()