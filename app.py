import datetime as dt
import altair as alt
import pandas as pd
import streamlit as st
import service
import theme
from preprocessing import ORDINAL

st.set_page_config(page_title="Return Intelligence", page_icon="📦", layout="wide")
PAGES = {"Dashboard Overview": "dashboard", "Return Prediction": "target", "Batch Prediction": "upload_file",
         "Model Performance": "monitoring", "Feature Insights": "lightbulb"}
st.sidebar.markdown("## ◎ ReturnIQ\nReturn Prediction System")
st.sidebar.caption("Analytics")
page = st.sidebar.radio("Navigation", list(PAGES), format_func=lambda p: f":material/{PAGES[p]}: {p}",
                        label_visibility="collapsed", key="nav")
with st.sidebar.container(border=True):
    st.caption("Active model")
    st.markdown("**Voting Classifier**")
    st.caption(f'Test accuracy {service.metrics()["Accuracy"]:.2%}')
theme.header(page, {
    "Dashboard Overview": "Order volume, returns and model performance at a glance.",
    "Return Prediction": "Fill in the order details to estimate how likely it is to be returned.",
    "Batch Prediction": "Score many orders from a CSV file, then download the results.",
    "Model Performance": "Results on the held-out test set and in cross-validation.",
    "Feature Insights": "Which inputs carry the most weight in the model."}[page])

nom = service.bundle["model"].named_steps["prep"]
cats = dict(zip(nom.transformers_[3][2], nom.named_transformers_["nom"].named_steps["encode"].categories_))


def bar(frame, x, y, horizontal=False):
    cat = alt.Y(f"{x}:N", sort="-x", title=None) if horizontal else alt.X(f"{x}:N", sort=None, title=None)
    val = alt.X(f"{y}:Q") if horizontal else alt.Y(f"{y}:Q")
    enc = {"y": cat, "x": val} if horizontal else {"x": cat, "y": val}
    st.altair_chart(alt.Chart(frame).mark_bar(color="#5B7BD5", cornerRadius=4).encode(tooltip=[x, y], **enc))


def choose(label, col):
    options = list(ORDINAL.get(col, [v for v in cats.get(col, []) if v != "missing"]))
    return st.selectbox(label, options, index=None, placeholder="Unknown (imputed)",
                        format_func=lambda v: str(v).title())


def number(label, low=0.0, high=None, step=1.0, help=None):
    return st.number_input(label, min_value=low, max_value=high, value=None, step=step, help=help,
                           placeholder="Leave empty if unknown")


if page == "Dashboard Overview":
    o = service.read("overview.json")
    m = service.metrics()
    st.button("Predict a return →", type="primary",
              on_click=lambda: st.session_state.update(nav="Return Prediction"))
    c = st.columns(4)
    theme.kpi(c[0], "🛒", "sky", "Total Orders", f'{o["orders"]:,}', "After duplicate removal")
    theme.kpi(c[1], "↩", "peach", "Return Rate", f'{o["returns"] / o["orders"]:.1%}', f'{o["returns"]:,} orders returned')
    theme.kpi(c[2], "◎", "mint", "Model Accuracy", f'{m["Accuracy"]:.2%}', "Test set · Voting Classifier")
    theme.kpi(c[3], "◔", "lilac", "Model F1-Score", f'{m["F1"]:.2%}', "Test set · Voting Classifier")

    def rates(key):
        return sorted([(k.title(), r / n) for k, (n, r) in o[key].items()], key=lambda x: -x[1])

    a, b = st.columns([2, 1])
    with a, st.container(border=True):
        st.markdown("**Orders and returns by month (2026)**")
        month = pd.DataFrame([{"Month": int(float(k)), "Orders": n, "Returns": r}
                              for k, (n, r) in o["month"].items() if k != "unknown"]).sort_values("Month")
        st.area_chart(month, x="Month", y=["Orders", "Returns"], color=["#3D86D6", "#EE9D4E"], stack=False)
        st.caption("Includes future-dated orders.")
    with b:
        theme.bars("Return rate by category", rates("category")[:6])
    a, b = st.columns(2)
    with a:
        theme.bars("Return vs non-return", [("No Return", 1 - o["returns"] / o["orders"]),
                                            ("Return", o["returns"] / o["orders"])])
    with b:
        theme.bars("Return rate by delivery status", rates("status"))
    stats = "".join(f"<div><small>{k}</small><b>{m[k]:.2%}</b></div>" for k in ["Accuracy", "F1", "Recall", "Precision"])
    theme.show(f'<div class="hero"><div><small>FINAL MODEL</small><b>Voting Classifier</b>'
               f'<small>Logistic Regression + KNN + Decision Tree</small></div>{stats}</div>')

elif page == "Return Prediction":
    low, high = st.sidebar.slider("Risk thresholds (business-defined)", 0.0, 1.0, (0.3, 0.6), 0.05)
    form_col, result_col = st.columns([2, 1])
    with form_col:
        with st.form("order"):
            r = {}
            with st.expander("A. Customer", expanded=True):
                a, b, c = st.columns(3)
                with a:
                    r["customer_city"] = choose("City", "customer_city")
                    r["customer_segment"] = choose("Segment", "customer_segment")
                    r["preferred_contact_channel"] = choose("Contact channel", "preferred_contact_channel")
                with b:
                    r["account_age_months"] = st.selectbox("Account age (months)", ["<1", *map(str, range(1, 21)), ">20"],
                                                           index=None, placeholder="Unknown (imputed)")
                    r["customer_rating"] = number("Rating (1-5)", 1.0, 5.0)
                with c:
                    r["survey_satisfaction_score"] = number("Survey score (1-10)", 1.0, 10.0, 0.1)
                    r["support_contact_count"] = number("Support contacts", 0, None, 1)
                st.caption("Rating, survey score and support contacts must be known before the return request.")
            with st.expander("B. Product", expanded=True):
                a, b = st.columns(2)
                with a:
                    r["product_category"] = choose("Category", "product_category")
                    r["product_weight_kg"] = number("Weight (kg)", 0.0, None, 0.1)
                with b:
                    r["package_size"] = choose("Package size", "package_size")
                    cert = st.selectbox("Product certification", ["No", "Yes"])
                    r["product_certification"] = "yes" if cert == "Yes" else None
            with st.expander("C. Order", expanded=True):
                a, b = st.columns(2)
                with a:
                    r["order_priority"] = choose("Priority", "order_priority")
                    r["order_value_band"] = choose("Value band (USD)", "order_value_band")
                with b:
                    date = st.date_input("Order date", value=None, max_value=dt.date.today())
                    r["order_date"] = date.strftime("%m/%d/%Y") if date else None
                    r["order_amount_hike_pct"] = number("Order amount hike (%)", 0.0, None, 0.1)
            with st.expander("D. Delivery", expanded=True):
                a, b = st.columns(2)
                with a:
                    r["delivery_status"] = choose("Delivery status", "delivery_status")
                    r["shipping_method"] = choose("Shipping method", "shipping_method")
                    r["promised_delivery_days"] = number("Promised delivery days", 0, None, 1)
                    r["delivery_attempts"] = number("Delivery attempts", 0, None, 1)
                with b:
                    r["warehouse_processing_hours"] = number("Warehouse processing (hours)", 0.0, 100.0, 0.5)
                    r["locker_distance_km"] = number("Locker distance (km)", 0.0, None, 0.1)
                    r["origin_zone_code"] = st.text_input("Origin zone code", help="Format as in the CSV: unit-region-...")
            with st.expander("E. Transaction", expanded=True):
                r["payment_method"] = choose("Payment method", "payment_method")
            go = st.form_submit_button("Predict Return", type="primary")

    with result_col:
        if not go:
            st.info("Complete the form, then press Predict Return.")
        if go:
            empty = [k for k, v in r.items() if v in (None, "") and k != "product_certification"]
            if len(empty) == len(service.REQUIRED) - 1:
                st.error("Enter at least one value before predicting.")
                st.stop()
            try:
                with st.spinner("Predicting..."):
                    out = service.predict(pd.DataFrame([r])).iloc[0]
            except ValueError as e:
                st.error(str(e))
                st.stop()
            p = float(out.return_probability)
            risk = "High" if p >= high else "Medium" if p >= low else "Low"
            with st.container(border=True):
                a = b = c = st
                a.metric("Prediction", out.prediction)
                b.metric("Return probability", f"{p:.1%}")
                c.metric("Risk level", risk)
                st.progress(p)
                st.caption("Model output (class-weighted, not calibrated). This is not accuracy or certainty.")
                if empty:
                    st.info(f"{len(empty)} empty field(s) were imputed by the pipeline: {', '.join(empty)}")
            advice = {"High": "Prioritise order monitoring and contact the customer proactively.",
                      "Medium": "Check the order again before and after delivery.",
                      "Low": "Continue standard fulfilment monitoring."}[risk]
            if r["delivery_status"] in ("delayed", "failed delivery"):
                advice += " Review delivery status, shipping method and delivery attempts."
            st.success(f"Operational suggestion (not a causal finding): {advice}")
            with st.expander("Input summary"):
                st.dataframe(pd.DataFrame({"Field": list(r), "Value": [str(v) if v not in (None, "") else "(empty)"
                                                                      for v in r.values()]}), hide_index=True)

elif page == "Batch Prediction":
    st.write("Upload orders using the original CSV column names. `order_id` is optional.")
    st.download_button("Download CSV template", ",".join(["order_id", *service.REQUIRED]) + "\n", "template.csv")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        try:
            raw = pd.read_csv(file, dtype=str)
            st.dataframe(raw.head(10))
            if raw.empty:
                raise ValueError("The file has no rows.")
            with st.spinner("Predicting..."):
                out = service.predict(raw)
        except Exception as e:
            st.error(f"Could not process the file: {e}")
            st.stop()
        if "order_id" in raw:
            out.insert(0, "order_id", raw["order_id"])
        a, b = st.columns(2)
        a.metric("Predicted returns", int((out.prediction == "Return").sum()), border=True)
        b.metric("Predicted non-returns", int((out.prediction == "No Return").sum()), border=True)
        st.dataframe(out, hide_index=True)
        st.download_button("Download results", out.to_csv(index=False), "predictions.csv", "text/csv")

elif page == "Model Performance":
    m = service.metrics()
    st.subheader("Best model: Tuned Voting Classifier")
    st.write("Soft voting of Logistic Regression, KNN and Decision Tree (weights 2:1:1).")
    for col, (name, value), tone in zip(st.columns(5), m.items(), theme.TONES):
        theme.kpi(col, "◎", tone, name, f"{value:.2%}", "Cross-validation" if name == "CV F1" else "Test set")
    a, b = st.columns(2)
    with a:
        st.write("**Confusion matrix (test set)**")
        st.table(pd.DataFrame(service.bundle["confusion"], index=["Actual No Return", "Actual Return"],
                              columns=["Pred. No Return", "Pred. Return"]))
    res = pd.DataFrame(service.read("stages.json")["results"]).drop(columns="cm")
    with b:
        metric = st.selectbox("Compare by", ["F1", "CV F1", "Accuracy", "Precision", "Recall"])
        st.bar_chart(res.pivot(index="model", columns="skenario", values=metric), stack=False)
    st.dataframe(res, hide_index=True)
    st.write("F1 is the main metric because only 25% of orders are returns. Voting had the highest CV F1 among "
             "tuned models; on test data it is practically tied with Random Forest.")
    st.warning("Limitations: (1) the timing of support contacts, survey score and rating is unverified; "
               "(2) the data has future order dates and returns for orders still in transit; (3) the 0.5 threshold "
               "is not optimised for business cost; (4) experimental results do not guarantee real-world performance.")

else:
    imp = pd.DataFrame(service.importance())
    theme.bars("Feature importance (mean F1 decrease)",
               [(r["Feature"], max(r["Mean F1 decrease"], 0)) for r in service.importance()], "{:.3f}")
    st.caption("Permutation importance on X_test (F1, 5 repeats, random state 42): the drop in F1 when a feature "
               "is shuffled. No SHAP values were computed, so none are shown.")
    st.dataframe(imp, hide_index=True)
    st.markdown("""**Associations seen in training data (approximate, not causal)**
- More than 2 support contacts: about 68% returns, against about 10% for 0-1.
- Lowest order amount hikes: about 48% returns; highest: about 7%.
- Lowest survey scores: about 50% returns; highest: about 7%.
- Ratings 1-3: about 30-38%; ratings 4-5: about 15%.""")
    st.write("**Logistic Regression component coefficients** (direction only, not the whole Voting model)")
    st.bar_chart(pd.Series(service.read("modeling.json")["coef"], name="Coefficient"), horizontal=True)
