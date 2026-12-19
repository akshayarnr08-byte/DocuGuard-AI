"""DocuGuard AI — Intelligent Document Tampering Detection System (Streamlit App)."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import config
from modules.feature_extraction import FEATURE_NAMES
from modules.prediction import (
    is_model_available,
    load_model_metrics,
    load_trained_model,
    predict_document,
)
from modules.preprocessing import InvalidImageError, load_image_from_bytes
from modules.report_generator import generate_pdf_report

PAGES = ["Home", "Document Analysis", "Model Performance", "About Project"]

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "mean_intensity": "Average grayscale pixel brightness (0-255)",
    "std_intensity": "Global pixel intensity spread / contrast",
    "image_entropy": "Shannon entropy of pixel intensity distribution (bits)",
    "edge_density": "Fraction of pixels detected as Canny edges",
    "laplacian_variance": "High-frequency edge sharpness indicator",
    "noise_mean": "Mean high-pass spatial noise residual",
    "noise_std": "Standard deviation of high-pass noise residual",
    "noise_block_inconsistency": "Block-to-block variation in local noise levels",
    "ela_mean": "Mean pixel difference after JPEG recompression",
    "ela_std": "Spread of JPEG recompression differences",
    "ela_p95": "95th percentile of JPEG ELA intensity",
    "ela_high_ratio": "Fraction of pixels with elevated ELA intensity",
    "ela_block_inconsistency": "Block-to-block variation in mean ELA response",
    "copy_move_match_count": "Non-local ORB keypoint self-matches",
    "copy_move_coherent_count": "Spatially coherent ORB matches sharing shift vectors",
    "local_contrast_inconsistency": "Block-to-block variation in local image contrast",
}


def _inject_custom_css() -> None:
    """Apply a clean dark-blue and white visual theme."""
    st.markdown(
        """
        <style>
        /* Sidebar dark navy theme */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0A192F 0%, #112A4E 100%);
            color: #F8FAFC;
        }
        section[data-testid="stSidebar"] * {
            color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label {
            background-color: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 8px;
            padding: 8px 12px;
            margin-bottom: 6px;
        }
        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
            background-color: rgba(59, 130, 246, 0.25);
        }

        /* Hero banner */
        .hero-banner {
            background: linear-gradient(135deg, #0F294A 0%, #1E3A8A 65%, #2563EB 100%);
            color: #FFFFFF;
            padding: 1.75rem 2rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
            box-shadow: 0 8px 24px rgba(15, 41, 74, 0.15);
        }
        .hero-title {
            font-size: 2rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .hero-sub {
            font-size: 1.05rem;
            color: #DBEAFE;
            margin: 0;
        }

        /* Cards */
        .dg-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 4px solid #1E3A8A;
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .dg-card h4 {
            color: #0F294A;
            margin-top: 0;
            margin-bottom: 0.45rem;
        }

        /* Result banners */
        .result-clean {
            background-color: #EFF6FF;
            border: 1px solid #93C5FD;
            border-left: 6px solid #1D4ED8;
            color: #0F294A;
            padding: 1rem 1.25rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .result-warn {
            background-color: #FEF3C7;
            border: 1px solid #FCD34D;
            border-left: 6px solid #D97706;
            color: #78350F;
            padding: 1rem 1.25rem;
            border-radius: 10px;
            margin-bottom: 1rem;
        }
        .disclaimer-box {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-left: 5px solid #0F294A;
            border-radius: 8px;
            padding: 0.9rem 1.1rem;
            font-size: 0.92rem;
            color: #334155;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    """Initialize required Streamlit session state keys."""
    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Home"
    if "uploader_nonce" not in st.session_state:
        st.session_state["uploader_nonce"] = 0
    if "analysis_cache" not in st.session_state:
        st.session_state["analysis_cache"] = None
    if "active_file_hash" not in st.session_state:
        st.session_state["active_file_hash"] = None


def _go_to_page(page_name: str) -> None:
    st.session_state["current_page"] = page_name


@st.cache_resource
def _get_cached_model() -> dict[str, Any] | None:
    """Cache the Joblib model bundle across reruns when present."""
    return load_trained_model()


def _render_sidebar() -> str:
    """Render sidebar navigation and system status indicators."""
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.5rem 0 1rem 0; border-bottom: 1px solid rgba(255,255,255,0.15);">
                <div style="font-size: 1.35rem; font-weight: 800; letter-spacing: -0.01em;">
                    🛡️ {config.PROJECT_NAME}
                </div>
                <div style="font-size: 0.82rem; color: #BFDBFE !important; margin-top: 2px;">
                    Forensic Screening Prototype
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")

        current_index = PAGES.index(st.session_state["current_page"])
        selected = st.radio(
            "Navigation",
            PAGES,
            index=current_index,
            label_visibility="collapsed",
        )
        if selected != st.session_state["current_page"]:
            st.session_state["current_page"] = selected

        st.write("")
        st.markdown("### System Status")
        model_ready = is_model_available()
        if model_ready:
            st.success("Random Forest Model: Loaded")
        else:
            st.warning("Random Forest Model: Not Trained")

        st.caption(
            f"Formats: {', '.join(ext.upper() for ext in config.ALLOWED_EXTENSIONS)} | "
            f"Max Size: {config.MAX_FILE_SIZE_MB} MB"
        )
        st.caption(f"Version {config.PROJECT_VERSION}")

    return st.session_state["current_page"]


def _render_home_page() -> None:
    """Render the Home dashboard page."""
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-title">🛡️ {config.PROJECT_NAME}</div>
            <div class="hero-sub">
                {config.PROJECT_SUBTITLE} — Computer Vision Forensics & Machine Learning Screening
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_intro, col_cta = st.columns([3, 1])
    with col_intro:
        st.markdown(
            """
            **DocuGuard AI** analyzes uploaded document images (JPG, JPEG, PNG) for potential
            visual manipulation indicators such as altered text regions, copy-move duplication,
            localized JPEG compression anomalies, and inconsistent spatial noise patterns.
            """
        )
    with col_cta:
        st.write("")
        st.button(
            "Upload Document →",
            type="primary",
            use_container_width=True,
            on_click=_go_to_page,
            args=("Document Analysis",),
        )

    metrics = load_model_metrics()
    model_ready = is_model_available()

    st.subheader("Project Statistics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Model Status", "Ready" if model_ready else "Needs Training")
    c2.metric("Forensic Features", str(len(FEATURE_NAMES)))
    c3.metric(
        "Synthetic Samples",
        str(metrics["total_samples"]) if metrics else "Not generated",
    )
    c4.metric(
        "Held-Out Test Accuracy",
        f"{metrics['accuracy'] * 100:.1f}%" if metrics else "N/A",
    )

    st.write("")
    st.subheader("How the System Works")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.markdown(
            """
            <div class="dg-card">
                <h4>1. Preprocessing</h4>
                <p>Validates file integrity, normalizes size and orientation, extracts grayscale,
                sharpness, and spatial noise residuals.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            """
            <div class="dg-card">
                <h4>2. Error Level Analysis</h4>
                <p>Recompresses the image at JPEG quality 90 to reveal regions with differing
                compression error levels.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            """
            <div class="dg-card">
                <h4>3. Copy-Move (ORB)</h4>
                <p>Uses OpenCV ORB keypoint matching to flag potentially duplicated visual
                blocks across the page.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s4:
        st.markdown(
            """
            <div class="dg-card">
                <h4>4. ML Screening & PDF</h4>
                <p>Combines 16 forensic features in a Random Forest classifier and builds a
                downloadable PDF screening report.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Important Limitations & Disclaimer")
    st.markdown(
        f'<div class="disclaimer-box"><strong>Forensic Screening Notice:</strong> {config.DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def _render_document_analysis_page() -> None:
    """Render document upload, forensic visualization, prediction, and PDF download."""
    st.title("Document Forensic Analysis")
    st.write(
        "Upload a document image (`JPG`, `JPEG`, or `PNG`, max "
        f"{config.MAX_FILE_SIZE_MB} MB) to run Error Level Analysis, ORB copy-move screening, "
        "noise inspection, and Random Forest classification."
    )

    if not is_model_available():
        st.warning(
            "No trained Random Forest model was found in `models/`. You can still inspect "
            "ELA, noise, and ORB forensic visualizations, or train the model first by running:\n\n"
            "```powershell\n"
            "python scripts/generate_dataset.py\n"
            "python -m modules.model_training\n"
            "```"
        )

    ctrl_col1, ctrl_col2 = st.columns([4, 1])
    with ctrl_col1:
        uploaded_file = st.file_uploader(
            "Choose a document image",
            type=list(config.ALLOWED_EXTENSIONS),
            key=f"doc_uploader_{st.session_state['uploader_nonce']}",
            help="Supported formats: JPG, JPEG, PNG. Uploaded images stay in memory only.",
        )
    with ctrl_col2:
        st.write("")
        st.write("")
        if st.button("Remove / Clear", use_container_width=True):
            st.session_state["uploader_nonce"] += 1
            st.session_state["analysis_cache"] = None
            st.session_state["active_file_hash"] = None
            st.rerun()

    if uploaded_file is None:
        st.info("Upload a document image above to preview it and begin forensic screening.")
        return

    file_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    try:
        pil_image = load_image_from_bytes(file_bytes, file_name=uploaded_file.name)
    except InvalidImageError as exc:
        st.error(f"Upload validation failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Could not read uploaded image: {exc}")
        return

    # Clear cached result if user replaced the file with a different image
    if st.session_state["active_file_hash"] != file_hash:
        st.session_state["analysis_cache"] = None
        st.session_state["active_file_hash"] = file_hash

    preview_col, meta_col = st.columns([1.4, 1])
    with preview_col:
        st.image(pil_image, caption=f"Uploaded Document: {uploaded_file.name}", use_container_width=True)
    with meta_col:
        st.markdown("#### Document Summary")
        w, h = pil_image.size
        size_kb = len(file_bytes) / 1024.0
        st.write(f"**File Name:** `{uploaded_file.name}`")
        st.write(f"**Original Resolution:** {w} × {h} px")
        st.write(f"**File Size:** {size_kb:.1f} KB")
        st.write(f"**Color Mode:** {pil_image.mode}")

        analyze_clicked = st.button("🔍 Analyze Document", type="primary", use_container_width=True)

    if analyze_clicked:
        with st.spinner("Running preprocessing, ELA, ORB copy-move, and ML screening..."):
            model_bundle = _get_cached_model() if is_model_available() else None
            result = predict_document(pil_image, model_bundle=model_bundle)
            st.session_state["analysis_cache"] = {
                "file_name": uploaded_file.name,
                "analyzed_at": datetime.now(timezone.utc),
                "result": result,
            }

    cached = st.session_state.get("analysis_cache")
    if cached is None:
        return

    result = cached["result"]
    artifacts = result["artifacts"]
    prep = artifacts["preprocessing"]
    ela = artifacts["ela"]
    copy_move = artifacts["copy_move"]
    features = result["features"]

    st.divider()
    st.subheader("Screening Results")

    if result["model_available"]:
        score = result["suspiciousness_score"]
        label = result["classification_label"]
        if result["predicted_class"] == 1:
            st.markdown(
                f'<div class="result-warn"><strong>Screening Outcome:</strong> {label}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="result-clean"><strong>Screening Outcome:</strong> {label}</div>',
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Suspiciousness Score", f"{score:.1f} / 100")
        m2.metric("ELA Block Inconsistency", f"{features['ela_block_inconsistency']:.2f}")
        m3.metric("Noise Block Inconsistency", f"{features['noise_block_inconsistency']:.2f}")
        m4.metric("ORB Coherent Matches", str(int(features["copy_move_coherent_count"])))

        st.progress(min(max(score / 100.0, 0.0), 1.0))
        st.caption(result["score_interpretation_note"])
    else:
        st.error(result["error"])

    # Observations & PDF download
    obs_col, pdf_col = st.columns([2.3, 1])
    with obs_col:
        st.markdown("#### Forensic Findings & Explanation")
        if result["observations"]:
            for obs in result["observations"]:
                st.write(f"- {obs}")
        else:
            st.write("Forensic visuals are displayed below. Train the model to enable ML scoring.")

    with pdf_col:
        st.markdown("#### Export Report")
        pdf_bytes = generate_pdf_report(
            file_name=cached["file_name"],
            analysis_result=result,
            analyzed_at=cached["analyzed_at"],
        )
        safe_stem = cached["file_name"].rsplit(".", 1)[0]
        st.download_button(
            label="📄 Download PDF Report",
            data=pdf_bytes,
            file_name=f"DocuGuard_Report_{safe_stem}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
        st.caption("Generated in memory; uploaded files are not stored permanently.")

    # Visual forensics tabs
    tab_ela, tab_cm, tab_prep, tab_feat = st.tabs(
        [
            "Error Level Analysis (ELA)",
            "Copy-Move Detection (ORB)",
            "Preprocessing & Noise",
            "Extracted Features",
        ]
    )

    with tab_ela:
        ela_view = st.radio(
            "ELA Visualization Mode",
            ["ELA Heatmap", "Amplified ELA Difference", "Highlighted Compression Regions"],
            horizontal=True,
        )
        c_orig, c_ela = st.columns(2)
        with c_orig:
            st.image(prep["resized_rgb"], caption="Normalized Original (512×512)", use_container_width=True)
        with c_ela:
            if ela_view == "ELA Heatmap":
                st.image(ela["ela_heatmap_rgb"], caption="ELA Heatmap (Inferno Scale)", use_container_width=True)
            elif ela_view == "Amplified ELA Difference":
                st.image(ela["ela_amplified_rgb"], caption=f"Amplified ELA (×{config.ELA_VISUAL_SCALE})", use_container_width=True)
            else:
                st.image(
                    ela["ela_highlighted_rgb"],
                    caption=f"Elevated ELA Regions ({len(ela['highlighted_regions'])} bounding box(es))",
                    use_container_width=True,
                )

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("ELA Mean", f"{ela['ela_mean']:.2f}")
        e2.metric("ELA Std Dev", f"{ela['ela_std']:.2f}")
        e3.metric("ELA 95th Percentile", f"{ela['ela_p95']:.2f}")
        e4.metric("High-ELA Pixel Ratio", f"{ela['ela_high_ratio'] * 100:.2f}%")
        st.info(ela["explanation"])

    with tab_cm:
        cm_left, cm_right = st.columns([1.4, 1])
        with cm_left:
            st.image(
                copy_move["annotated_image"],
                caption="ORB Copy-Move Keypoint Matches",
                use_container_width=True,
            )
        with cm_right:
            st.metric("Total ORB Keypoints", str(copy_move["keypoints_count"]))
            st.metric("Non-Local Candidate Matches", str(copy_move["match_count"]))
            st.metric("Spatially Coherent Matches", str(copy_move["coherent_match_count"]))
            st.write(f"**Status:** {copy_move['status_message']}")
            if copy_move["matches_summary"]:
                st.dataframe(
                    pd.DataFrame(copy_move["matches_summary"]),
                    use_container_width=True,
                    hide_index=True,
                )
        st.warning(copy_move["heuristic_warning"])

    with tab_prep:
        p1, p2, p3 = st.columns(3)
        p1.image(prep["resized_rgb"], caption="Resized RGB (512×512)", use_container_width=True)
        p2.image(prep["gray"], caption="Grayscale Conversion", use_container_width=True)
        p3.image(
            prep["noise"]["noise_visual"],
            caption="Amplified High-Pass Noise Residual",
            use_container_width=True,
        )

        qual = prep["quality"]
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Sharpness (Laplacian Var)", f"{qual['laplacian_variance']:.1f}")
        q2.metric("Mean Brightness", f"{qual['brightness_mean']:.1f}")
        q3.metric("Contrast Std Dev", f"{qual['contrast_std']:.1f}")
        q4.metric("Noise Block Inconsistency", f"{prep['noise']['noise_block_inconsistency']:.2f}")
        st.caption(f"Quality Assessment: {qual['sharpness_label']} | {qual['exposure_label']}.")

    with tab_feat:
        feat_df = pd.DataFrame(
            [
                {
                    "Feature": name,
                    "Value": round(features[name], 4),
                    "Description": FEATURE_DESCRIPTIONS.get(name, ""),
                }
                for name in FEATURE_NAMES
            ]
        )
        st.dataframe(feat_df, use_container_width=True, hide_index=True)


def _render_model_performance_page() -> None:
    """Render real model evaluation metrics, confusion matrix, and feature importances."""
    st.title("Model Performance & Evaluation")
    metrics = load_model_metrics()

    if metrics is None:
        st.warning(
            "Model evaluation metrics (`models/model_metrics.json`) were not found. "
            "Run the synthetic dataset generator and training script first:"
        )
        st.code(
            "python scripts/generate_dataset.py\npython -m modules.model_training",
            language="powershell",
        )
        return

    st.info(metrics.get("evaluation_note", ""))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    c2.metric("Precision", f"{metrics['precision'] * 100:.2f}%")
    c3.metric("Recall", f"{metrics['recall'] * 100:.2f}%")
    c4.metric("F1-Score", f"{metrics['f1_score'] * 100:.2f}%")

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Model Type", metrics["model_type"])
    s2.metric("Train Samples", f"{metrics['train_samples']} ({metrics['train_templates']} templates)")
    s3.metric("Test Samples", f"{metrics['test_samples']} ({metrics['test_templates']} templates)")
    s4.metric("Trained At", metrics["trained_at"])

    col_cm, col_fi = st.columns(2)

    with col_cm:
        st.subheader("Confusion Matrix (Held-Out Synthetic Test Set)")
        cm = metrics["confusion_matrix"]
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        im = ax_cm.imshow(cm, cmap="Blues")
        ax_cm.figure.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)
        labels = ["Untampered (0)", "Tampered (1)"]
        ax_cm.set_xticks([0, 1], labels=labels)
        ax_cm.set_yticks([0, 1], labels=labels)
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("Actual Label")
        ax_cm.set_title("Confusion Matrix")

        max_val = max(max(row) for row in cm) if cm else 1
        for i in range(2):
            for j in range(2):
                val = cm[i][j]
                txt_color = "white" if val > max_val * 0.55 else "#0F172A"
                ax_cm.text(j, i, str(val), ha="center", va="center", color=txt_color, fontsize=13, fontweight="bold")
        fig_cm.tight_layout()
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col_fi:
        st.subheader("Random Forest Feature Importances")
        importances = metrics.get("feature_importances", {})
        top_items = list(importances.items())[:10][::-1]
        names = [item[0] for item in top_items]
        vals = [item[1] for item in top_items]

        fig_fi, ax_fi = plt.subplots(figsize=(6, 4.2))
        ax_fi.barh(names, vals, color="#1E3A8A")
        ax_fi.set_xlabel("Importance Score")
        ax_fi.set_title("Top 10 Forensic Features")
        ax_fi.grid(axis="x", linestyle="--", alpha=0.4)
        fig_fi.tight_layout()
        st.pyplot(fig_fi)
        plt.close(fig_fi)

    st.subheader("Per-Class Evaluation Summary")
    report = metrics.get("classification_report", {})
    rows = []
    for cls_key in ("Untampered (0)", "Tampered (1)"):
        if cls_key in report:
            r = report[cls_key]
            rows.append(
                {
                    "Class": cls_key,
                    "Precision": round(r["precision"], 4),
                    "Recall": round(r["recall"], 4),
                    "F1-Score": round(r["f1-score"], 4),
                    "Support": int(r["support"]),
                }
            )
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_about_page() -> None:
    """Render project background, architecture, limitations, and disclaimer."""
    st.title("About DocuGuard AI")

    st.markdown(
        """
        ### Project Overview
        **DocuGuard AI – Intelligent Document Tampering Detection System** is an end-to-end
        computer vision and machine learning screening prototype. It combines classical image
        forensics with a supervised Random Forest classifier to flag potentially manipulated
        regions in uploaded document images.

        ### Forensic Techniques Used
        1. **Preprocessing & Noise Analysis:** Standardizes image geometry (`512×512`), inspects
           Laplacian sharpness and exposure, and computes a Gaussian high-pass residual to
           measure spatial noise consistency across an 8×8 grid.
        2. **Error Level Analysis (ELA):** Recompresses the document at JPEG quality 90 and
           measures pixel-wise compression differences. Recently pasted or differently compressed
           regions often produce higher local ELA energy.
        3. **Copy-Move Detection (ORB):** Detects local Oriented FAST and Rotated BRIEF (ORB)
           keypoints and matches descriptors across non-local coordinates to surface potential
           region duplication.
        4. **Template-Isolated Machine Learning Pipeline:** Generates synthetic invoices,
           certificates, and forms; splits original templates into independent train/test pools
           before applying manipulations (preventing data leakage); and trains a Scikit-learn
           Random Forest classifier saved with Joblib.

        ### Key Limitations
        - **Synthetic Training Domain:** Because real forged document datasets are restricted and
          unavailable locally, the classifier is trained on synthetic documents and controlled
          manipulations. Real-world scans, camera photos, and messaging-app recompression differ
          from synthetic data.
        - **ELA Ambiguity:** Sharp typography, PNG-to-JPEG conversion, and multiple legitimate
          saves can elevate ELA responses without any tampering.
        - **ORB Heuristic False Positives:** Repeating fonts, table lines, checkboxes, and
          logos in clean documents naturally share similar ORB descriptors.
        - **Unstructured Content:** Extreme blur, heavy rotation, or ultra-low resolution
          reduces forensic signal reliability.
        """
    )

    st.markdown(
        f'<div class="disclaimer-box"><strong>Disclaimer:</strong> {config.DISCLAIMER_TEXT}</div>',
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title=f"{config.PROJECT_NAME} — Document Tampering Screening",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _init_session_state()

    page = _render_sidebar()
    if page == "Home":
        _render_home_page()
    elif page == "Document Analysis":
        _render_document_analysis_page()
    elif page == "Model Performance":
        _render_model_performance_page()
    else:
        _render_about_page()


if __name__ == "__main__":
    main()
