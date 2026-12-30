
"""Streamlit dashboard for FinAgent MLOps."""

import os
import time

import requests
import streamlit as st

API_URL = os.getenv(
    "FINAGENT_API_URL",
    "http://127.0.0.1:8000",
).rstrip("/")


st.set_page_config(
    page_title="FinAgent MLOps",
    page_icon="📊",
    layout="wide",
)

st.title("📊 FinAgent MLOps")
st.caption(
    "AI-powered financial document analysis and comparison."
)


def show_error(response):
    """Display a useful error from the API response."""

    try:
        detail = response.json().get("detail", response.text)
    except ValueError:
        detail = response.text

    st.error(f"API error ({response.status_code}): {detail}")


def check_api():
    """Check whether the FastAPI backend is available."""

    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=10,
        )

        if response.ok:
            st.success("Backend connected successfully.")
            return True

        show_error(response)

    except requests.RequestException as exc:
        st.error(f"Cannot connect to the backend: {exc}")

    return False


with st.sidebar:
    st.header("Backend status")
    check_api()

    st.divider()

    st.write("API address:")
    st.code(API_URL)


ingestion_tab, analysis_tab = st.tabs(
    ["📁 Document Ingestion", "💬 Financial Analysis"]
)


with ingestion_tab:

    st.header("Ingest financial documents")

    sec_tab, upload_tab = st.tabs(
        ["SEC EDGAR", "Upload Document"]
    )

    with sec_tab:

        st.subheader("Download filings from SEC EDGAR")

        with st.form("sec_ingestion_form"):

            ticker = st.text_input(
                "Company ticker",
                value="MSFT",
            )

            form_type = st.selectbox(
                "Filing type",
                ["10-K", "10-Q"],
            )

            limit = st.number_input(
                "Number of filings",
                min_value=1,
                max_value=10,
                value=3,
            )

            sec_submit = st.form_submit_button(
                "Download and Index"
            )

        if sec_submit:

            if not ticker.strip():
                st.warning("Please enter a company ticker.")

            else:

                with st.spinner(
                    "Downloading, processing and indexing filings..."
                ):

                    try:
                        response = requests.post(
                            f"{API_URL}/ingest",
                            data={
                                "ticker": ticker.strip().upper(),
                                "form_type": form_type,
                                "limit": int(limit),
                            },
                            timeout=600,
                        )

                        if response.ok:

                            data = response.json()

                            st.success(
                                "SEC ingestion completed successfully!"
                            )

                            st.json(data["documents"])

                        else:
                            show_error(response)

                    except requests.RequestException as exc:
                        st.error(f"Ingestion request failed: {exc}")

    with upload_tab:

        st.subheader("Upload a financial document")

        with st.form("upload_form"):

            upload_ticker = st.text_input(
                "Company ticker",
                value="MSFT",
            )

            upload_year = st.number_input(
                "Filing year",
                min_value=1900,
                max_value=2100,
                value=2025,
            )

            document_type = st.selectbox(
                "Document type",
                ["10-K", "10-Q"],
            )

            uploaded_file = st.file_uploader(
                "Choose a PDF or HTML document",
                type=["pdf", "html", "htm"],
            )

            upload_submit = st.form_submit_button(
                "Upload and Index"
            )

        if upload_submit:

            if not upload_ticker.strip():
                st.warning("Please enter a company ticker.")

            elif uploaded_file is None:
                st.warning("Please select a document.")

            else:

                with st.spinner(
                    "Processing and indexing your document..."
                ):

                    try:
                        response = requests.post(
                            f"{API_URL}/ingest",
                            data={
                                "ticker": upload_ticker.strip().upper(),
                                "year": int(upload_year),
                                "document_type": document_type,
                            },
                            files={
                                "file": (
                                    uploaded_file.name,
                                    uploaded_file.getvalue(),
                                    uploaded_file.type
                                    or "application/octet-stream",
                                )
                            },
                            timeout=600,
                        )

                        if response.ok:

                            data = response.json()

                            st.success(
                                "Document uploaded and indexed successfully!"
                            )

                            st.json(data["documents"])

                        else:
                            show_error(response)

                    except requests.RequestException as exc:
                        st.error(f"Upload failed: {exc}")


with analysis_tab:

    st.header("Ask FinAgent")

    st.write(
        "Ask questions about financial filings "
        "that have already been indexed."
    )

    question = st.text_area(
        "Your financial question",
        placeholder=(
            "What was Microsoft's revenue in fiscal year 2025?"
        ),
        height=120,
    )

    if st.button(
        "Analyze",
        type="primary",
        use_container_width=True,
    ):

        if len(question.strip()) < 3:
            st.warning("Please enter a valid question.")

        else:

            with st.spinner(
                "Analyzing financial documents..."
            ):

                try:
                    start_ts = time.perf_counter()
                    response = requests.post(
                        f"{API_URL}/query",
                        json={
                            "question": question.strip(),
                        },
                        timeout=600,
                    )
                    elapsed_s = time.perf_counter() - start_ts

                    if response.ok:

                        result = response.json()

                        st.success(f"Analysis completed in {elapsed_s:.1f}s!")

                        st.subheader("Answer")
                        st.markdown(result["answer"])

                        st.subheader("Query intent")
                        st.code(result["intent"])

                        st.subheader("Sources and citations")

                        if result["citations"]:

                            for index, citation in enumerate(
                                result["citations"],
                                start=1,
                            ):

                                with st.expander(
                                    f"Source {index}: {citation}"
                                ):
                                    st.write(citation)

                        else:
                            st.warning(
                                "No citations were returned."
                            )

                    else:
                        show_error(response)

                except requests.RequestException as exc:
                    st.error(f"Analysis request failed: {exc}")