import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
# -------------------------------
# Load Dataset
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("resume_dataset.csv")  # change path if needed
    return df
df = load_data()

st.title("AI-Powered Resume Screening Dashboard")

# -------------------------------
# Dataset Overview
# -------------------------------
st.header("Dataset Overview")
st.write("Shape:", df.shape)
st.dataframe(df.head())
st.subheader("Missing Values")
st.write(df.isnull().sum())

st.subheader("Basic Statistics")
st.write(df.describe())
# -------------------------------
# Data Analysis Visualizations
# -------------------------------
st.header("Data Analysis Visualizations")

# Shortlisted vs Rejected
st.subheader("Shortlisted vs Rejected Candidates")
fig, ax = plt.subplots()
sns.countplot(x='Recruiter Decision', data=df, palette='Set2', ax=ax)
ax.set_title('Overall Distribution of Shortlisted vs Rejected Candidates')
st.pyplot(fig)

# AI Score by Decision
st.subheader("AI Score Distribution by Decision")
fig, ax = plt.subplots()
sns.boxplot(x='Recruiter Decision', y='AI Score (0-100)', data=df, palette='Set3', ax=ax)
st.pyplot(fig)
# Experience by Decision
st.subheader("Experience (Years) Distribution by Decision")
fig, ax = plt.subplots()
sns.boxplot(x='Recruiter Decision', y='Experience (Years)', data=df, palette='Set1', ax=ax)
st.pyplot(fig)
# -------------------------------
# Preprocessing Pipeline
# -------------------------------
X = df.drop(columns=['Recruiter Decision', 'Resume_ID'], errors='ignore')
y = df['Recruiter Decision'].map({'Reject':0, 'Hire':1})

categorical_features = X.select_dtypes(include='object').columns
numerical_features = X.select_dtypes(include='number').columns

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ]
)

# -------------------------------
# Train Random Forest (Best Model)
# -------------------------------
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', rf_model)
])
pipeline.fit(X, y)

# -------------------------------
# Model Performance
# -------------------------------
st.header("Model Performance: Random Forest")

# Confusion Matrix
y_pred = pipeline.predict(X)
cm = confusion_matrix(y, y_pred, labels=[0,1])

fig, ax = plt.subplots()
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Reject','Hire'])
disp.plot(ax=ax, cmap=plt.cm.Blues, colorbar=False)
st.pyplot(fig)
# Feature Importance
st.subheader("Top Features Importance")
rf_features = pipeline.named_steps['classifier'].feature_importances_
feature_names = pipeline.named_steps['preprocessor'].get_feature_names_out()
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': rf_features})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(10)

fig, ax = plt.subplots(figsize=(8,5))
sns.barplot(x='Importance', y='Feature', data=importance_df, palette='viridis', ax=ax)
st.pyplot(fig)
# -------------------------------
# Predict Candidate Section
# -------------------------------
st.header("Predict Candidate Shortlisting")

st.write("Enter resume details below:")

# Input form
with st.form("prediction_form"):
    ai_score = st.slider("AI Score (0-100)", 0, 100, 50)
    experience = st.number_input("Experience (Years)", min_value=0, max_value=50, value=2)
    projects = st.number_input("Projects Count", min_value=0, max_value=50, value=1)
    salary = st.number_input("Salary Expectation ($)", min_value=1000, max_value=200000, value=50000)
    
    education = st.selectbox("Education Level", df['Education'].unique())
    job_role = st.selectbox("Job Role", df['Job Role'].unique())
    certifications = st.selectbox("Certifications", df['Certifications'].dropna().unique())
submit = st.form_submit_button("Predict")

if submit:
        # Create input DataFrame
        input_df = pd.DataFrame({
            'AI Score (0-100)': [ai_score],
            'Experience (Years)': [experience],
            'Projects Count': [projects],
            'Salary Expectation ($)': [salary],
            'Education': [education],
            'Job Role': [job_role],
            'Certifications': [certifications]
        })
        prediction = pipeline.predict(input_df)[0]
        result = "Hire " if prediction==1 else "Reject "
        st.success(f"Prediction: {result}")
