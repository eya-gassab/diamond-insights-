
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# =========================================================
# CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Diamond Insights | The Diamond Laboratory",
    page_icon="💎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Palette
IVORY = "#F7F5F0"
WHITE = "#FEFDFB"
CHARCOAL = "#242321"
GOLD = "#B49A67"
STONE = "#858078"
LIGHT_GOLD = "#E9E0CE"

FEATURES = [
    "carat", "cut", "color", "clarity",
    "depth", "table", "x", "y", "z"
]

# =========================================================
# DESIGN SYSTEM
# =========================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');

.stApp {
    background-color: #F7F5F0;
    color: #242321;
    font-family: 'DM Sans', sans-serif;
}

header[data-testid="stHeader"] {
    background: transparent;
}

h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #242321 !important;
}

p, label, span, div {
    font-family: 'DM Sans', sans-serif;
}

[data-testid="stSidebar"] {
    background-color: #242321;
}

[data-testid="stSidebar"] * {
    color: #F7F5F0 !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 4px;
}

.st-key-home_hero {
    background: #242321;
    color: #F7F5F0;
    padding: 48px 42px;
    border-radius: 4px;
    margin: 12px 0 32px 0;
    border-bottom: 3px solid #B49A67;
}

.home-hero-title {
    color: #F7F5F0 !important;
    font-size: 48px;
    line-height: 1.15;
    margin-bottom: 12px;
}

.home-hero-description {
    color: #D7D0C4;
    font-size: 15px;
    line-height: 1.8;
    max-width: 650px;
}

.home-hero-eyebrow {
    color: #B49A67;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-bottom: 15px;
}

.st-key-home_hero [data-testid="stImage"] img {
    display: block;
    width: 100%;
    height: auto;
    max-height: 350px;
    object-fit: contain;
    filter: drop-shadow(0 12px 26px rgba(180, 154, 103, 0.28));
}

@media (max-width: 640px) {
    .st-key-home_hero {
        padding: 30px 22px;
    }

    .home-hero-title {
        font-size: 38px;
    }

    .st-key-home_hero [data-testid="stImage"] img {
        max-height: 280px;
    }
}

.section-label {
    color: #B49A67;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: 8px;
}

.metric-box {
    background: #FEFDFB;
    border: 1px solid #E9E0CE;
    padding: 20px;
    min-height: 115px;
    border-radius: 3px;
}

.metric-label {
    color: #858078;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-value {
    color: #242321;
    font-family: 'Playfair Display', serif;
    font-size: 29px;
    font-weight: 600;
    margin-top: 8px;
}

.result-box {
    background: #242321;
    color: #F7F5F0;
    padding: 30px;
    border-radius: 4px;
    border-left: 4px solid #B49A67;
}

.result-label {
    color: #D7D0C4;
    font-size: 12px;
    text-transform: uppercase;
    letter-spacing: 2px;
}

.result-price {
    color: #D6BD87;
    font-family: 'Playfair Display', serif;
    font-size: 42px;
    font-weight: 600;
    margin: 10px 0;
}

.gold-line {
    width: 55px;
    height: 2px;
    background: #B49A67;
    margin: 12px 0 22px 0;
}

div.stButton > button,
div.stFormSubmitButton > button {
    background-color: #242321;
    color: #F7F5F0;
    border: 1px solid #242321;
    border-radius: 2px;
    padding: 10px 22px;
    transition: 0.2s;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background-color: #B49A67;
    border-color: #B49A67;
    color: white;
}

div[data-testid="stMetric"] {
    background: #FEFDFB;
    border: 1px solid #E9E0CE;
    padding: 15px;
    border-radius: 3px;
}

hr {
    border-color: #E9E0CE;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# =========================================================
# DATA AND MODEL LOADING
# =========================================================

@st.cache_data
def load_data():
    df = pd.read_csv("data/diamonds.csv")

    # Remove only automatically generated index columns
    unnamed = [
        col for col in df.columns
        if str(col).lower().startswith("unnamed:")
    ]
    if unnamed:
        df = df.drop(columns=unnamed)

    missing = set(FEATURES + ["price"]) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {missing}")

    df_clean = df[
        (df["x"] > 0) &
        (df["y"] > 0) &
        (df["z"] > 0)
    ].copy()

    return df, df_clean


@st.cache_resource
def load_models():
    pipe_lr = joblib.load("models/linear_regression.joblib")
    pipe_dt = joblib.load("models/decision_tree.joblib")
    return pipe_lr, pipe_dt


@st.cache_data
def get_evaluation_data():
    _, df = load_data()

    X = df[FEATURES]
    y = df["price"]

    return train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )


df_raw, df_clean = load_data()
pipe_lr, pipe_dt = load_models()
X_train, X_test, y_train, y_test = get_evaluation_data()


# =========================================================
# METRICS
# =========================================================

def evaluate_model(name, model):
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    return {
        "Model": name,
        "MAE Train": mean_absolute_error(y_train, train_pred),
        "MAE Test": mean_absolute_error(y_test, test_pred),
        "RMSE Test": np.sqrt(mean_squared_error(y_test, test_pred)),
        "R² Train": r2_score(y_train, train_pred),
        "R² Test": r2_score(y_test, test_pred)
    }


@st.cache_data
def calculate_metrics():
    return pd.DataFrame([
        evaluate_model("Linear Regression", pipe_lr),
        evaluate_model("Decision Tree", pipe_dt)
    ])


metrics_df = calculate_metrics()


# =========================================================
# REUSABLE COMPONENTS
# =========================================================

def section_heading(eyebrow, title, description=None):
    st.markdown(
        f'<div class="section-label">{eyebrow}</div>',
        unsafe_allow_html=True
    )
    st.subheader(title)

    if description:
        st.caption(description)


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-box">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def format_money(value):
    return f"${value:,.2f}"


def apply_chart_style(fig, height=400):
    fig.update_layout(
        height=height,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(
            family="DM Sans",
            color=CHARCOAL
        ),
        margin=dict(l=25, r=25, t=45, b=25),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            y=-0.2
        )
    )

    fig.update_xaxes(
        showgrid=True,
        gridcolor="#EEEAE2",
        zeroline=False
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EEEAE2",
        zeroline=False
    )

    return fig


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

with st.sidebar:
    st.markdown("""
    <div style="padding: 18px 0 28px 0;">
        <div style="font-size: 35px;">◇</div>
        <div style="font-family: 'Playfair Display'; font-size: 25px;">
            Diamond Insights
        </div>
        <div style="color: #B49A67; font-size: 10px; letter-spacing: 3px;">
            THE DIAMOND LABORATORY
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**NAVIGATION**")

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Data Explorer",
            "Model Lab",
            "Price Studio",
            "Methodology"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.caption("MACHINE LEARNING PROJECT")
    st.caption("Linear Regression · Decision Tree")


# =========================================================
# HOME
# =========================================================

if page == "Home":

    with st.container(key="home_hero"):
        left, right = st.columns([1.3, 1], vertical_alignment="center")

        with left:
            st.markdown("""
            <div class="home-hero-eyebrow">A DATA SCIENCE EXPERIENCE</div>
            <h1 class="home-hero-title">Beyond the<br>brilliance.</h1>
            <p class="home-hero-description">
                Discover how the physical characteristics and quality
                of a diamond influence its price through machine learning.
                Explore the data, compare predictive models and estimate
                the value of a diamond.
            </p>
            """, unsafe_allow_html=True)

        with right:
            st.image(
                "assets/diamond.png",
                width="stretch",
                alt="Round brilliant-cut diamond with a symmetrical, faceted light pattern",
            )

    section_heading(
        "THE COLLECTION",
        "A closer look at the data",
        "An overview of the dataset used to train and evaluate our models."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("DIAMONDS ANALYZED", f"{len(df_clean):,}")

    with c2:
        metric_card("FEATURES", "09")

    with c3:
        metric_card(
            "MEDIAN PRICE",
            format_money(df_clean["price"].median())
        )

    st.write("")
    st.markdown('<div class="gold-line"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.3, 1])

    with left:
        section_heading("THE OBJECTIVE", "Understanding diamond value")

        st.write("""
        A diamond's price is influenced by several characteristics:
        weight, cut, color, clarity and physical dimensions.

        Our project investigates these relationships using two
        regression approaches:

        - **Linear Regression:** a simple statistical baseline.
        - **Decision Tree:** a model capable of learning non-linear patterns.
        """)

    with right:
        section_heading("EXPLORE THE LAB", "Your journey")

        st.markdown("""
        **01 — Data Explorer**

        Explore distributions and relationships.

        **02 — Model Lab**

        Compare the performance of both models.

        **03 — Price Studio**

        Generate an estimate for a diamond.

        **04 — Methodology**

        Understand the technical approach.
        """)


# =========================================================
# DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    section_heading(
        "01 / DATA EXPLORATION",
        "Inside the diamond dataset",
        "Explore the dataset and investigate the characteristics associated with diamond prices."
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("OBSERVATIONS", f"{len(df_clean):,}")

    with c2:
        metric_card("FEATURES", "9")

    with c3:
        metric_card("AVERAGE PRICE", format_money(df_clean["price"].mean()))

    with c4:
        metric_card("MEDIAN CARAT", f"{df_clean['carat'].median():.2f}")

    st.write("")

    # Filters
    st.markdown("#### Explore a subset")

    f1, f2, f3 = st.columns(3)

    with f1:
        selected_cut = st.multiselect(
            "Cut",
            options=sorted(df_clean["cut"].unique()),
            default=sorted(df_clean["cut"].unique())
        )

    with f2:
        selected_color = st.multiselect(
            "Color",
            options=sorted(df_clean["color"].unique()),
            default=sorted(df_clean["color"].unique())
        )

    with f3:
        selected_clarity = st.multiselect(
            "Clarity",
            options=sorted(df_clean["clarity"].unique()),
            default=sorted(df_clean["clarity"].unique())
        )

    filtered = df_clean[
        df_clean["cut"].isin(selected_cut) &
        df_clean["color"].isin(selected_color) &
        df_clean["clarity"].isin(selected_clarity)
    ]

    st.caption(f"{len(filtered):,} observations match your filters.")

    if filtered.empty:
        st.warning("No observations match the selected filters.")
    else:
        left, right = st.columns(2)

        with left:
            fig = px.histogram(
                filtered,
                x="price",
                nbins=45,
                title="Distribution of diamond prices",
                color_discrete_sequence=[GOLD]
            )
            fig.update_xaxes(title="Price ($)")
            fig.update_yaxes(title="Number of diamonds")
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)

        with right:
            fig = px.scatter(
                filtered.sample(
                    min(3000, len(filtered)),
                    random_state=42
                ),
                x="carat",
                y="price",
                color="cut",
                opacity=0.55,
                title="Carat vs price",
                color_discrete_sequence=[
                    GOLD, "#77736C", "#C7B58F", "#47443F", "#A49A87"
                ]
            )
            fig.update_xaxes(title="Carat")
            fig.update_yaxes(title="Price ($)")
            st.plotly_chart(apply_chart_style(fig), use_container_width=True)

        st.markdown("#### Price distribution by cut")

        fig = px.box(
            filtered,
            x="cut",
            y="price",
            color="cut",
            title="How does cut relate to price?",
            color_discrete_sequence=[
                GOLD, "#77736C", "#C7B58F", "#47443F", "#A49A87"
            ]
        )
        fig.update_xaxes(title="Cut")
        fig.update_yaxes(title="Price ($)")
        st.plotly_chart(apply_chart_style(fig), use_container_width=True)

        with st.expander("Explore the observations"):
            st.dataframe(
                filtered.head(100),
                use_container_width=True,
                hide_index=True
            )

        with st.expander("Descriptive statistics"):
            st.dataframe(
                filtered.describe().T,
                use_container_width=True
            )


# =========================================================
# MODEL LAB
# =========================================================

elif page == "Model Lab":

    section_heading(
        "02 / MODEL EVALUATION",
        "Inside the Model Lab",
        "Two regression approaches. One prediction problem. Which model performs better?"
    )

    st.markdown("#### Performance comparison")

    display_metrics = metrics_df.copy()

    for col in display_metrics.columns:
        if col != "Model":
            display_metrics[col] = display_metrics[col].round(3)

    st.dataframe(
        display_metrics,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "MAE and RMSE are expressed in dollars. "
        "For these metrics, lower values indicate better performance. "
        "For R², values closer to 1 generally indicate a better fit."
    )

    st.markdown("---")
    st.markdown("#### Model performance")

    metric_choice = st.selectbox(
        "Choose a metric to compare",
        ["MAE Test", "RMSE Test", "R² Test", "MAE Train"]
    )

    fig = px.bar(
        metrics_df,
        x="Model",
        y=metric_choice,
        color="Model",
        text_auto=".3f",
        title=f"Model comparison — {metric_choice}",
        color_discrete_sequence=[GOLD, CHARCOAL]
    )

    st.plotly_chart(
        apply_chart_style(fig, 350),
        use_container_width=True
    )

    st.markdown("---")
    st.markdown("#### Actual price vs predicted price")

    selected_model = st.selectbox(
        "Select a model",
        ["Linear Regression", "Decision Tree"]
    )

    selected_pipe = pipe_lr if selected_model == "Linear Regression" else pipe_dt
    predictions = selected_pipe.predict(X_test)

    comparison_df = pd.DataFrame({
        "Actual price": y_test,
        "Predicted price": predictions
    })

    fig = px.scatter(
        comparison_df,
        x="Actual price",
        y="Predicted price",
        opacity=0.35,
        title=f"{selected_model} — Test set",
        color_discrete_sequence=[GOLD]
    )

    max_value = max(
        comparison_df["Actual price"].max(),
        comparison_df["Predicted price"].max()
    )

    fig.add_trace(go.Scatter(
        x=[0, max_value],
        y=[0, max_value],
        mode="lines",
        name="Perfect prediction",
        line=dict(color=CHARCOAL, dash="dash")
    ))

    fig.update_xaxes(title="Actual price ($)")
    fig.update_yaxes(title="Predicted price ($)")

    st.plotly_chart(
        apply_chart_style(fig, 450),
        use_container_width=True
    )

    # Dynamic conclusion
    best_model = metrics_df.loc[metrics_df["MAE Test"].idxmin()]
    worst_model = metrics_df.loc[metrics_df["MAE Test"].idxmax()]

    st.markdown("#### What do the results tell us?")

    st.markdown(f"""
    <div class="metric-box">
        <div class="section-label">RESULTS INTERPRETATION</div>
        <h3>{best_model["Model"]}</h3>
        <p>
            This model obtains the lowest test MAE:
            <strong>{format_money(best_model["MAE Test"])}</strong>.
        </p>
        <p>
            The other model, {worst_model["Model"]}, obtains a test MAE of
            <strong>{format_money(worst_model["MAE Test"])}</strong>.
        </p>
        <p>
            This comparison is based on the selected test split.
            It does not by itself establish that one model will perform
            better on every possible diamond.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Overfitting indicator
    st.markdown("#### Training vs testing performance")

    overfit_df = metrics_df.melt(
        id_vars="Model",
        value_vars=["R² Train", "R² Test"],
        var_name="Dataset",
        value_name="R²"
    )

    fig = px.bar(
        overfit_df,
        x="Model",
        y="R²",
        color="Dataset",
        barmode="group",
        title="R² on training and test sets",
        color_discrete_sequence=[GOLD, CHARCOAL]
    )

    st.plotly_chart(
        apply_chart_style(fig, 350),
        use_container_width=True
    )


# =========================================================
# PRICE STUDIO
# =========================================================

elif page == "Price Studio":

    section_heading(
        "03 / PRICE ESTIMATION",
        "The Price Studio",
        "Configure a diamond and let the models estimate its price."
    )

    st.markdown("""
    <div class="metric-box" style="margin-bottom:20px;">
        <div class="section-label">YOUR DIAMOND</div>
        <p>
            Enter the characteristics below. You can compare both models
            using the same diamond configuration.
        </p>
    </div>
    """, unsafe_allow_html=True)

    with st.form("diamond_form"):

        st.markdown("#### 01 — Quality characteristics")

        c1, c2, c3 = st.columns(3)

        with c1:
            carat = st.number_input(
                "Carat",
                min_value=0.20,
                max_value=5.01,
                value=0.70,
                step=0.05
            )

        with c2:
            cut = st.selectbox(
                "Cut",
                ["Fair", "Good", "Very Good", "Premium", "Ideal"],
                index=4
            )

        with c3:
            color = st.selectbox(
                "Color",
                ["J", "I", "H", "G", "F", "E", "D"],
                index=4
            )

        st.markdown("#### 02 — Clarity and proportions")

        c1, c2, c3 = st.columns(3)

        with c1:
            clarity = st.selectbox(
                "Clarity",
                ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
                index=3
            )

        with c2:
            depth = st.number_input(
                "Depth (%)",
                min_value=43.0,
                max_value=79.0,
                value=61.8,
                step=0.1
            )

        with c3:
            table = st.number_input(
                "Table (%)",
                min_value=43.0,
                max_value=95.0,
                value=57.0,
                step=0.5
            )

        st.markdown("#### 03 — Physical dimensions (mm)")

        c1, c2, c3 = st.columns(3)

        with c1:
            x_dim = st.number_input(
                "Length — x",
                min_value=3.0,
                max_value=11.0,
                value=5.70,
                step=0.05
            )

        with c2:
            y_dim = st.number_input(
                "Width — y",
                min_value=3.0,
                max_value=11.0,
                value=5.72,
                step=0.05
            )

        with c3:
            z_dim = st.number_input(
                "Depth — z",
                min_value=1.5,
                max_value=7.0,
                value=3.53,
                step=0.05
            )

        submitted = st.form_submit_button(
            "Estimate diamond price",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame([{
            "carat": carat,
            "cut": cut,
            "color": color,
            "clarity": clarity,
            "depth": depth,
            "table": table,
            "x": x_dim,
            "y": y_dim,
            "z": z_dim
        }], columns=FEATURES)

        pred_lr = float(pipe_lr.predict(input_df)[0])
        pred_dt = float(pipe_dt.predict(input_df)[0])

        st.markdown("---")
        st.markdown("#### Your estimation results")

        r1, r2 = st.columns(2)

        with r1:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">LINEAR REGRESSION</div>
                <div class="result-price">{format_money(pred_lr)}</div>
                <div style="color:#D7D0C4; font-size:12px;">
                    Statistical baseline
                </div>
            </div>
            """, unsafe_allow_html=True)

        with r2:
            st.markdown(f"""
            <div class="result-box">
                <div class="result-label">DECISION TREE</div>
                <div class="result-price">{format_money(pred_dt)}</div>
                <div style="color:#D7D0C4; font-size:12px;">
                    Non-linear regression model
                </div>
            </div>
            """, unsafe_allow_html=True)

        difference = abs(pred_lr - pred_dt)

        st.write("")
        st.metric(
            "Difference between model predictions",
            format_money(difference)
        )

        st.caption(
            "The difference reflects how the two trained models respond "
            "to the same input characteristics."
        )

        if pred_lr < 0 or pred_dt < 0:
            st.warning(
                "At least one model produced a negative estimate. "
                "This is a possible limitation of regression predictions, "
                "especially for unusual input combinations."
            )

        st.info(
            "These values are statistical estimates based on the training "
            "dataset. They are not guaranteed real-world market prices."
        )


# =========================================================
# METHODOLOGY
# =========================================================

elif page == "Methodology":

    section_heading(
        "04 / TECHNICAL APPROACH",
        "Behind the predictions",
        "A look at the methodology, preprocessing and evaluation choices."
    )

    st.markdown("### The prediction problem")

    st.write("""
    The objective is to predict the price of a diamond using its physical
    and quality characteristics.

    Since the target variable `price` is continuous, this is a supervised
    regression problem.
    """)

    st.markdown("---")
    st.markdown("### Dataset structure")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Numerical variables**")
        st.write("""
        - carat
        - depth
        - table
        - x
        - y
        - z
        """)

    with c2:
        st.markdown("**Categorical variables**")
        st.write("""
        - cut
        - color
        - clarity
        """)

    st.markdown("---")
    st.markdown("### Data preprocessing")

    st.write("""
    - The target variable is `price`.
    - The explanatory variables are the nine remaining characteristics.
    - Observations with zero physical dimensions (`x`, `y` or `z`) are excluded.
    - Categorical variables are encoded using OneHotEncoder.
    - Numerical and categorical preprocessing is included in the model pipelines.
    """)

    st.markdown("---")
    st.markdown("### Models")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### Linear Regression")
        st.write("""
        A regression model that estimates the target using a linear
        combination of explanatory variables.

        It serves as a baseline for comparison.
        """)

    with c2:
        st.markdown("#### Decision Tree Regressor")
        st.write("""
        A tree-based regression model that divides the feature space
        into regions and predicts a value for each region.

        Its maximum depth is limited to control model complexity.
        """)

    st.markdown("---")
    st.markdown("### Evaluation strategy")

    st.write("""
    The dataset is divided into training and testing subsets:

    - 80% for training.
    - 20% for testing.
    - `random_state=42` for reproducibility.
    """)

    st.markdown("#### Evaluation metrics")

    st.markdown("""
    | Metric | Meaning | Better result |
    |---|---|---|
    | MAE | Average absolute prediction error | Lower |
    | RMSE | Error metric penalizing large errors | Lower |
    | R² | Proportion of variance explained | Closer to 1 |
    """)

    st.markdown("---")
    st.markdown("### Limitations")

    st.write("""
    - The models learn from the available dataset, not from live market prices.
    - Certification, brand, provenance and seller margins are not included.
    - A strong overall metric does not guarantee an accurate individual prediction.
    - Predictions may be less reliable for unusual combinations of features.
    """)


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.markdown("""
<div style="text-align:center; padding:15px 0 25px 0;">
    <div style="color:#B49A67; font-size:11px; letter-spacing:3px;">
        DIAMOND INSIGHTS
    </div>
    <div style="color:#858078; font-size:11px; margin-top:7px;">
        THE DIAMOND LABORATORY · MACHINE LEARNING PROJECT
    </div>
</div>
""", unsafe_allow_html=True)
