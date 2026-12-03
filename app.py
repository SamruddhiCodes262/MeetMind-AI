
import streamlit as st
import joblib
import csv
import os
import uuid
from datetime import datetime

# -----------------------------------------
# 1. PAGE CONFIGURATION
# -----------------------------------------

st.set_page_config(
    page_title="ResolveAI",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------
# 2. CUSTOM DESIGN
# -----------------------------------------

st.markdown("""
<style>
.stApp {
    background-color: #f5f7fc;
}

.block-container {
    padding-top: 2rem;
}

[data-testid="stSidebar"] {
    background-color: #101b35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

.hero {
    background: linear-gradient(120deg, #172554, #4338ca);
    padding: 35px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    color: white;
    font-size: 42px;
    margin-bottom: 8px;
}

.hero p {
    color: #e0e7ff;
    font-size: 17px;
}

</style>
""", unsafe_allow_html=True)

# -----------------------------------------
# 3. LOAD AI MODELS
# -----------------------------------------

@st.cache_resource
def load_models():
    return joblib.load("ticket_triage_models.pkl")

models = load_models()

vectorizer = models["vectorizer"]
category_model = models["category_model"]
category_encoder = models["category_encoder"]
urgency_model = models["urgency_model"]
urgency_encoder = models["urgency_encoder"]

# -----------------------------------------
# 4. SUPPORT TEAM ASSIGNMENT
# -----------------------------------------

teams = {
    "Account": "Account Support Team",
    "Billing": "Billing Support Team",
    "Product": "Product Support Team",
    "Technical": "Technical Support Team"
}

# -----------------------------------------
# 5. SESSION STATE
# -----------------------------------------

if "tickets" not in st.session_state:
    st.session_state.tickets = []

if "prediction" not in st.session_state:
    st.session_state.prediction = None

if "review_submitted" not in st.session_state:
    st.session_state.review_submitted = False

# -----------------------------------------
# 6. SIDEBAR NAVIGATION
# -----------------------------------------

st.sidebar.title("🤖 ResolveAI")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    ["Dashboard", "New Complaint"],
    key="navigation"
)

# -----------------------------------------
# 7. DASHBOARD
# -----------------------------------------

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>🤖 ResolveAI</h1>
        <p>Smart Customer Support Ticket Triage</p>
    </div>
    """, unsafe_allow_html=True)

    st.header("Dashboard")

    total_tickets = len(st.session_state.tickets)

    high_priority = sum(
        1 for ticket in st.session_state.tickets
        if ticket["urgency"] == "High"
    )

    pending_reviews = sum(
        1 for ticket in st.session_state.tickets
        if ticket["review_required"]
        and not ticket.get("reviewed", False)
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Tickets", total_tickets)
    col2.metric("High Priority", high_priority)
    col3.metric("Pending Reviews", pending_reviews)

    st.markdown("---")

    st.subheader("Create a New Support Ticket")

    st.write(
        "Enter a customer complaint to get an AI-powered prediction."
    )

    st.info("Select 'New Complaint' from the sidebar to get started.")

# -----------------------------------------
# 8. NEW CUSTOMER COMPLAINT
# -----------------------------------------

elif page == "New Complaint":

    st.title("New Customer Complaint")

    st.write(
        "Enter customer details and describe the issue below."
    )

    with st.form("complaint_form"):

        customer_name = st.text_input("Customer Name")

        customer_email = st.text_input(
            "Email Address (Optional)"
        )

        complaint = st.text_area(
            "Describe Your Complaint",
            placeholder="Enter the customer's issue here..."
        )

        analyze = st.form_submit_button(
            "Analyze Complaint",
            type="primary"
        )

    # -------------------------------------
    # 9. AI PREDICTION
    # -------------------------------------

    if analyze:

        if not customer_name.strip():
            st.error("Please enter the customer name.")

        elif not complaint.strip():
            st.error("Please enter a customer complaint.")

        else:

            complaint_vector = vectorizer.transform([complaint])

            category_prediction = category_model.predict(
                complaint_vector
            )

            urgency_prediction = urgency_model.predict(
                complaint_vector
            )

            category = category_encoder.inverse_transform(
                category_prediction
            )[0]

            urgency = urgency_encoder.inverse_transform(
                urgency_prediction
            )[0]

            category_confidence = (
                max(category_model.predict_proba(complaint_vector)[0])
                * 100
            )

            urgency_confidence = (
                max(urgency_model.predict_proba(complaint_vector)[0])
                * 100
            )

            review_required = (
                category_confidence < 60
                or urgency_confidence < 60
            )

            ticket = {
                "ticket_id": str(uuid.uuid4())[:8].upper(),
                "customer_name": customer_name.strip(),
                "customer_email": customer_email.strip(),
                "complaint": complaint.strip(),
                "category": category,
                "urgency": urgency,
                "category_confidence": category_confidence,
                "urgency_confidence": urgency_confidence,
                "review_required": review_required,
                "reviewed": False
            }

            st.session_state.prediction = ticket
            st.session_state.review_submitted = False

            st.session_state.tickets.append(ticket)

    # -------------------------------------
    # 10. DISPLAY PREDICTION RESULTS
    # -------------------------------------

    if st.session_state.prediction:

        result = st.session_state.prediction

        st.markdown("---")

        st.subheader("AI Prediction Results")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("#### Customer")

            st.write(result["customer_name"])

            st.markdown("#### Category")

            st.info(result["category"])

            st.markdown("#### Assigned Team")

            st.write(
                teams.get(
                    result["category"],
                    "General Support Team"
                )
            )

        with col2:

            st.markdown("#### Ticket ID")

            st.write(result["ticket_id"])

            st.markdown("#### Urgency")

            if result["urgency"] == "High":
                st.error(result["urgency"])

            elif result["urgency"] == "Medium":
                st.warning(result["urgency"])

            else:
                st.success(result["urgency"])

        # ---------------------------------
        # 11. CONFIDENCE SCORES
        # ---------------------------------

        st.markdown("### Confidence Scores")

        st.write("Category Confidence")

        st.progress(
            int(result["category_confidence"])
        )

        st.write(
            f'{result["category_confidence"]:.2f}%'
        )

        st.write("Urgency Confidence")

        st.progress(
            int(result["urgency_confidence"])
        )

        st.write(
            f'{result["urgency_confidence"]:.2f}%'
        )

        # ---------------------------------
        # 12. HUMAN REVIEW SYSTEM
        # ---------------------------------

        if result["review_required"]:

            st.warning("Human Review Required")

            if not result["reviewed"]:

                st.subheader("Human Review Panel")

                categories = [
                    "Account",
                    "Billing",
                    "Product",
                    "Technical"
                ]

                urgencies = [
                    "Low",
                    "Medium",
                    "High"
                ]

                with st.form("human_review_form"):

                    decision = st.radio(
                        "Review Decision",
                        [
                            "Approve Prediction",
                            "Reject Prediction"
                        ]
                    )

                    corrected_category = st.selectbox(
                        "Confirm or Correct Category",
                        categories,
                        index=categories.index(
                            result["category"]
                        )
                    )

                    corrected_urgency = st.selectbox(
                        "Confirm or Correct Urgency",
                        urgencies,
                        index=urgencies.index(
                            result["urgency"]
                        )
                    )

                    submit_review = st.form_submit_button(
                        "Submit Human Review",
                        type="primary"
                    )

                if submit_review:

                    file_name = "human_review_records.csv"

                    file_exists = os.path.isfile(file_name)

                    with open(
                        file_name,
                        "a",
                        newline="",
                        encoding="utf-8"
                    ) as file:

                        writer = csv.writer(file)

                        if not file_exists:

                            writer.writerow([
                                "Date",
                                "Ticket ID",
                                "Customer Name",
                                "Customer Email",
                                "Complaint",
                                "Predicted Category",
                                "Predicted Urgency",
                                "Review Decision",
                                "Corrected Category",
                                "Corrected Urgency"
                            ])

                        writer.writerow([
                            datetime.now().strftime(
                                "%Y-%m-%d %H:%M:%S"
                            ),
                            result["ticket_id"],
                            result["customer_name"],
                            result["customer_email"],
                            result["complaint"],
                            result["category"],
                            result["urgency"],
                            decision,
                            corrected_category,
                            corrected_urgency
                        ])

                    result["reviewed"] = True
                    result["review_decision"] = decision
                    result["final_category"] = corrected_category
                    result["final_urgency"] = corrected_urgency

                    st.session_state.review_submitted = True

                    st.rerun()

            else:

                st.success(
                    "Human Review Submitted Successfully!"
                )

                st.write(
                    "Review Decision:",
                    result["review_decision"]
                )

                st.write(
                    "Final Category:",
                    result["final_category"]
                )

                st.write(
                    "Final Urgency:",
                    result["final_urgency"]
                )

        else:

            st.success("Automatically Assigned")

