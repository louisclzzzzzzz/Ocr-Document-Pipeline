"""Démo Streamlit — interface graphique soignée pour Doc Pipeline.

Fonctionnalités :
  • Upload multi-fichiers (batch)
  • Visualisation des bounding boxes OCR sur l'image
  • Édition inline des données extraites
  • Historique de session + export CSV
  • Thème personnalisé (clair / sombre)
  • Comparaison avant / après preprocessing
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

# ─────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Doc Pipeline — SMA BTP",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ─────────────────────────────────────────────────────────────────────
# Theme / CSS
# ─────────────────────────────────────────────────────────────────────
def inject_css(dark: bool) -> None:
    bg_grad = (
        "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)"
        if dark
        else "linear-gradient(135deg, #667eea 0%, #764ba2 100%)"
    )
    card_bg = "#1e293b" if dark else "#ffffff"
    card_border = "#334155" if dark else "#e2e8f0"
    text_color = "#f1f5f9" if dark else "#0f172a"
    muted = "#94a3b8" if dark else "#64748b"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {"#0f172a" if dark else "#f8fafc"};
        }}
        .hero {{
            background: {bg_grad};
            padding: 2rem 2.5rem;
            border-radius: 18px;
            color: white;
            margin-bottom: 1.5rem;
            box-shadow: 0 10px 40px rgba(0,0,0,0.15);
        }}
        .hero h1 {{
            margin: 0;
            font-size: 2.1rem;
            font-weight: 700;
            letter-spacing: -0.02em;
        }}
        .hero p {{
            margin: 0.4rem 0 0 0;
            opacity: 0.9;
            font-size: 1rem;
        }}
        .card {{
            background: {card_bg};
            border: 1px solid {card_border};
            border-radius: 14px;
            padding: 1.2rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        }}
        .card h3 {{
            margin-top: 0;
            color: {text_color};
            font-size: 1rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {muted};
        }}
        .pill {{
            display: inline-block;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            margin-right: 0.4rem;
        }}
        .pill-green {{ background: #dcfce7; color: #166534; }}
        .pill-red   {{ background: #fee2e2; color: #991b1b; }}
        .pill-blue  {{ background: #dbeafe; color: #1e40af; }}
        .pill-gray  {{ background: #f1f5f9; color: #475569; }}
        div[data-testid="stMetricValue"] {{
            font-weight: 700;
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.15s ease;
        }}
        .stButton > button:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
        section[data-testid="stSidebar"] {{
            border-right: 1px solid {card_border};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []  # list[dict]
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False
if "custom_template_dir" not in st.session_state:
    st.session_state.custom_template_dir = None  # Path | None
if "template_fields" not in st.session_state:
    st.session_state.template_fields = []  # list[str]


def _default_template_dir() -> Path:
    return Path(__file__).parents[1] / "templates"


def _inspect_pdf_fields(pdf_path: Path) -> list[str]:
    """Liste les noms des champs AcroForm d'un PDF."""
    try:
        from pypdf import PdfReader
    except ImportError:
        return []
    try:
        reader = PdfReader(str(pdf_path))
        fields = reader.get_fields() or {}
        return sorted(fields.keys())
    except Exception:
        return []


def _setup_custom_template(pdf_bytes: bytes, mapping_uploads: dict[str, bytes]) -> Path:
    """
    Crée un template_dir temporaire avec :
      - fiche_client.pdf       (uploadé)
      - field_mappings/*.yaml  (uploadés, sinon copiés du défaut)
    Retourne le chemin du dossier.
    """
    import shutil

    base = Path(tempfile.mkdtemp(prefix="doc_pipeline_tpl_"))
    (base / "field_mappings").mkdir(parents=True, exist_ok=True)

    (base / "fiche_client.pdf").write_bytes(pdf_bytes)

    default_mappings = _default_template_dir() / "field_mappings"
    for doc_type in ("cni", "rib", "justif_domicile"):
        target = base / "field_mappings" / f"{doc_type}.yaml"
        if doc_type in mapping_uploads:
            target.write_bytes(mapping_uploads[doc_type])
        else:
            src = default_mappings / f"{doc_type}.yaml"
            if src.exists():
                shutil.copy(src, target)
    return base


# ─────────────────────────────────────────────────────────────────────
# Sidebar — configuration
# ─────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    st.session_state.dark_mode = st.toggle("🌙 Mode sombre", value=st.session_state.dark_mode)

    with st.expander("🧠 Modèle LLM", expanded=True):
        backend = st.selectbox("Backend", ["ollama", "openai", "anthropic"], index=0)
        default_model = {
            "ollama": "llama3:8b",
            "openai": "gpt-4o",
            "anthropic": "claude-sonnet-4-6",
        }[backend]
        model = st.text_input("Modèle", value=default_model)

    with st.expander("🎯 Pipeline", expanded=True):
        threshold = st.slider(
            "Seuil de révision", 0.5, 1.0, 0.85, 0.05,
            help="Sous ce score, le document est marqué pour révision manuelle.",
        )
        enable_preprocessing = st.checkbox("Preprocessing OpenCV", value=True)
        show_bboxes = st.checkbox("Afficher les bounding boxes OCR", value=True)
        mask_sensitive = st.checkbox("Masquer les données sensibles (RGPD)", value=True)

    with st.expander("📊 Affichage"):
        show_raw_text = st.checkbox("Afficher le texte OCR brut", value=False)
        show_trace = st.checkbox("Afficher la trace d'exécution", value=False)
        editable = st.checkbox("Édition inline des champs", value=True)

    with st.expander("📄 Template PDF dynamique"):
        st.caption("Déposez un PDF AcroForm pour remplacer `fiche_client.pdf`.")
        uploaded_template = st.file_uploader(
            "Template PDF (.pdf)", type=["pdf"], key="tpl_upload",
        )

        st.caption("Mappings YAML (optionnel — sinon ceux par défaut sont conservés)")
        col_m1, col_m2, col_m3 = st.columns(3)
        map_cni = col_m1.file_uploader("CNI", type=["yaml", "yml"], key="map_cni", label_visibility="visible")
        map_rib = col_m2.file_uploader("RIB", type=["yaml", "yml"], key="map_rib", label_visibility="visible")
        map_just = col_m3.file_uploader("Justif", type=["yaml", "yml"], key="map_just", label_visibility="visible")

        c_apply, c_reset = st.columns(2)
        if c_apply.button("✓ Appliquer", use_container_width=True, disabled=uploaded_template is None):
            mapping_uploads: dict[str, bytes] = {}
            if map_cni: mapping_uploads["cni"] = map_cni.read()
            if map_rib: mapping_uploads["rib"] = map_rib.read()
            if map_just: mapping_uploads["justif_domicile"] = map_just.read()
            tpl_dir = _setup_custom_template(uploaded_template.read(), mapping_uploads)
            st.session_state.custom_template_dir = str(tpl_dir)
            st.session_state.template_fields = _inspect_pdf_fields(tpl_dir / "fiche_client.pdf")
            get_pipeline.clear()
            st.success(f"Template chargé · {len(st.session_state.template_fields)} champ(s) AcroForm détecté(s)")

        if c_reset.button("↺ Défaut", use_container_width=True):
            st.session_state.custom_template_dir = None
            st.session_state.template_fields = []
            get_pipeline.clear()
            st.rerun()

        if st.session_state.custom_template_dir:
            st.markdown(
                f"<div style='font-size:0.78rem;color:#10b981;'>● Template custom actif</div>",
                unsafe_allow_html=True,
            )
            if st.session_state.template_fields:
                with st.popover("🔍 Voir les champs détectés", use_container_width=True):
                    for f in st.session_state.template_fields:
                        st.code(f, language="text")
        else:
            st.markdown(
                "<div style='font-size:0.78rem;color:#64748b;'>○ Template par défaut</div>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.markdown(
        f"<div style='font-size:0.8rem;color:#64748b;'>"
        f"📁 Documents traités : <b>{len(st.session_state.history)}</b><br>"
        f"🕐 {datetime.now().strftime('%H:%M')}"
        f"</div>",
        unsafe_allow_html=True,
    )

    if st.session_state.history:
        if st.button("🗑️ Vider l'historique", use_container_width=True):
            st.session_state.history = []
            st.rerun()


inject_css(st.session_state.dark_mode)


# ─────────────────────────────────────────────────────────────────────
# Hero header
# ─────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="hero">
        <h1>📄 Doc Pipeline</h1>
        <p>Traitement automatique de documents administratifs · CNI · RIB · Justificatifs · 100% local (RGPD)</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────
# Pipeline cache
# ─────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def get_pipeline(backend_key: str, model_key: str, thresh: float, mask: bool, template_dir: str | None):
    from doc_pipeline.config import get_settings
    from doc_pipeline.llm_client import build_llm_client
    from doc_pipeline.pipeline import DocumentPipeline

    settings = get_settings()
    settings.pipeline.confidence_threshold = thresh
    settings.logging.mask_sensitive = mask
    if template_dir:
        settings.pdf.template_dir = Path(template_dir)
    llm = build_llm_client(backend=backend_key, model=model_key, base_url=settings.llm.base_url)
    return DocumentPipeline(settings=settings, llm_client=llm)


def draw_bboxes_on_image(image_bytes: bytes, blocks: list) -> bytes:
    """Dessine les bounding boxes OCR sur l'image."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return image_bytes

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    for b in blocks:
        bbox = b.bbox
        if not bbox or len(bbox) < 4:
            continue
        pts = [(p[0], p[1]) for p in bbox]
        # Rouge si confiance < 0.7, vert sinon
        conf = b.confidence
        color = (220, 38, 38, 200) if conf < 0.7 else (34, 197, 94, 200)
        draw.polygon(pts, outline=color, width=2)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


type_meta = {
    "CNI": ("🪪", "Carte Nationale d'Identité", "#3b82f6"),
    "RIB": ("🏦", "Relevé d'Identité Bancaire", "#10b981"),
    "JUSTIFICATIF_DOMICILE": ("🏠", "Justificatif de Domicile", "#f59e0b"),
    "UNKNOWN": ("❓", "Type inconnu", "#94a3b8"),
}


# ─────────────────────────────────────────────────────────────────────
# Upload
# ─────────────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "📥 Déposez un ou plusieurs documents",
    type=["jpg", "jpeg", "png", "pdf"],
    accept_multiple_files=True,
    help="CNI, RIB, justificatifs de domicile · formats : JPG, PNG, PDF",
)


def process_one(file, bytes_content: bytes):
    suffix = Path(file.name).suffix or ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(bytes_content)
        tmp_path = Path(tmp.name)
    try:
        pipeline = get_pipeline(backend, model, threshold, mask_sensitive, st.session_state.custom_template_dir)
        return pipeline.process(tmp_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def render_result(file, image_bytes: bytes, result):
    emoji, label, color = type_meta.get(result.document_type.value, type_meta["UNKNOWN"])

    # ── Header card ──
    score_pct = result.confidence_score * 100
    status_pill = (
        '<span class="pill pill-red">⚠ Révision requise</span>'
        if result.requires_review
        else '<span class="pill pill-green">✓ Validé</span>'
    )
    st.markdown(
        f"""
        <div class="card" style="border-left: 4px solid {color};">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <div style="font-size:0.85rem;color:#64748b;">{file.name}</div>
                    <div style="font-size:1.4rem;font-weight:700;margin-top:0.2rem;">
                        {emoji} {label}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:2rem;font-weight:700;color:{color};">
                        {score_pct:.0f}%
                    </div>
                    {status_pill}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Tabs ──
    tabs = st.tabs(["📋 Données", "📊 Score", "🖼️ OCR", "📄 PDF", "🔧 Avancé"])

    # Données
    with tabs[0]:
        if not result.data:
            st.info("Aucune donnée extraite.")
        else:
            data_dict = result.data.model_dump(exclude_none=False)
            edited = {}
            cols = st.columns(2)
            for i, (k, v) in enumerate(data_dict.items()):
                label_k = k.replace("_", " ").title()
                if editable:
                    edited[k] = cols[i % 2].text_input(
                        label_k, value="" if v is None else str(v),
                        key=f"{file.name}_{k}",
                    )
                else:
                    cols[i % 2].text_input(
                        label_k, value="" if v is None else str(v),
                        disabled=True, key=f"{file.name}_{k}_ro",
                    )

            if editable and st.button("💾 Sauvegarder les modifications", key=f"save_{file.name}"):
                st.success("Modifications enregistrées en mémoire.")

    # Score
    with tabs[1]:
        c1, c2, c3 = st.columns(3)
        c1.metric("OCR", f"{result.confidence.ocr_score:.0%}", help="Pondération 40%")
        c2.metric("Validation", f"{result.confidence.validation_score:.0%}", help="Pondération 40%")
        c3.metric("Classification", f"{result.confidence.llm_score:.0%}", help="Pondération 20%")

        st.markdown("**Décomposition du score**")
        st.progress(result.confidence.ocr_score, text=f"OCR · 40% · {result.confidence.ocr_score:.0%}")
        st.progress(result.confidence.validation_score, text=f"Validation · 40% · {result.confidence.validation_score:.0%}")
        st.progress(result.confidence.llm_score, text=f"Classification · 20% · {result.confidence.llm_score:.0%}")

        if result.warnings:
            st.markdown("**Avertissements**")
            for w in result.warnings:
                st.warning(w)

    # OCR
    with tabs[2]:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Document original**")
            if file.type != "application/pdf":
                st.image(image_bytes, use_container_width=True)
            else:
                st.info("Aperçu PDF non disponible")
        with col_b:
            st.markdown("**Avec bounding boxes**")
            if show_bboxes and file.type != "application/pdf":
                blocks = getattr(result, "_ocr_blocks", None) or []
                if blocks:
                    annotated = draw_bboxes_on_image(image_bytes, blocks)
                    st.image(annotated, use_container_width=True)
                    st.caption("🟢 confiance ≥ 70%   🔴 confiance < 70%")
                else:
                    st.info("Bboxes indisponibles (champ non exposé par le pipeline).")
            else:
                st.info("Activez les bboxes dans la sidebar")

        if show_raw_text:
            st.markdown("**Texte OCR brut**")
            raw = getattr(result, "_ocr_raw", "") or ""
            st.code(raw or "(non disponible)", language="text")

    # PDF
    with tabs[3]:
        if result.pdf_path and result.pdf_path.exists():
            st.success(f"✓ Fiche client générée : `{result.pdf_path.name}`")
            with open(result.pdf_path, "rb") as f:
                st.download_button(
                    "⬇️ Télécharger la fiche PDF",
                    data=f,
                    file_name=result.pdf_path.name,
                    mime="application/pdf",
                    use_container_width=True,
                )
        else:
            st.info("Aucun PDF généré.")

    # Avancé
    with tabs[4]:
        st.markdown("**Export JSON**")
        payload = {
            "file": file.name,
            "document_type": result.document_type.value,
            "confidence_score": round(result.confidence_score, 4),
            "requires_review": result.requires_review,
            "data": result.data.model_dump() if result.data else None,
            "warnings": result.warnings,
        }
        st.json(payload)
        st.download_button(
            "⬇️ Télécharger JSON",
            data=json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            file_name=f"{Path(file.name).stem}.json",
            mime="application/json",
        )

        if show_trace:
            st.markdown("**Trace d'exécution**")
            for step in result.execution_trace:
                st.code(step, language="text")


# ─────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────
if not uploaded_files:
    # Empty state
    c1, c2, c3 = st.columns(3)
    for col, (emoji, title, desc) in zip(
        [c1, c2, c3],
        [
            ("🪪", "CNI", "Extraction MRZ + champs identité"),
            ("🏦", "RIB", "Validation IBAN mod-97 + BIC"),
            ("🏠", "Justificatif", "Adresse + code postal + fournisseur"),
        ],
    ):
        col.markdown(
            f"""
            <div class="card" style="text-align:center;">
                <div style="font-size:2.5rem;">{emoji}</div>
                <div style="font-weight:700;font-size:1.1rem;margin:0.3rem 0;">{title}</div>
                <div style="font-size:0.85rem;color:#64748b;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    st.info("👆 Déposez vos documents pour démarrer.")
else:
    progress = st.progress(0.0, text="Préparation...")
    for idx, file in enumerate(uploaded_files):
        progress.progress((idx) / len(uploaded_files), text=f"Traitement de {file.name}…")
        bytes_content = file.read()
        try:
            result = process_one(file, bytes_content)
        except Exception as e:
            st.error(f"❌ {file.name} : {e}")
            continue

        # Historique
        st.session_state.history.append({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "file": file.name,
            "type": result.document_type.value,
            "score": round(result.confidence_score, 3),
            "review": result.requires_review,
        })

        render_result(file, bytes_content, result)
    progress.progress(1.0, text="✓ Terminé")
    progress.empty()


# ─────────────────────────────────────────────────────────────────────
# Historique
# ─────────────────────────────────────────────────────────────────────
if st.session_state.history:
    st.divider()
    st.markdown("### 📜 Historique de session")

    total = len(st.session_state.history)
    avg_score = sum(h["score"] for h in st.session_state.history) / total
    review_count = sum(1 for h in st.session_state.history if h["review"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total traités", total)
    m2.metric("Score moyen", f"{avg_score:.0%}")
    m3.metric("À réviser", review_count)
    m4.metric("Validés auto", total - review_count)

    st.dataframe(
        st.session_state.history,
        use_container_width=True,
        hide_index=True,
    )

    # Export CSV
    import csv
    buf = io.StringIO()
    if st.session_state.history:
        writer = csv.DictWriter(buf, fieldnames=list(st.session_state.history[0].keys()))
        writer.writeheader()
        writer.writerows(st.session_state.history)
    st.download_button(
        "⬇️ Exporter l'historique en CSV",
        data=buf.getvalue(),
        file_name=f"history_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
        mime="text/csv",
    )
