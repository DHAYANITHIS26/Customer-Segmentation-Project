# Customer Segmentation Using Machine Learning 🎯

An end-to-end Data Science and Machine Learning project that classifies retail customers into distinct purchasing profiles using unsupervised clustering algorithms. This project features a clean, modular Python codebase, a comprehensive Jupyter notebook detailing exploratory analysis and experimentation, and a high-fidelity, interactive **Streamlit dashboard** for executive business reporting.

---

## 📌 Project Overview & Objective

In retail and e-commerce, a "one-size-fits-all" marketing strategy leads to low conversion rates and poor retention. By grouping customers with similar demographic features and buying habits, businesses can design personalized marketing strategies, build tailored retention plans, and uncover cross-selling opportunities.

This project implements:
1. **Realistic Data Generation**: Synthesized a retail customer database ($N = 1,500$) incorporating realistic dependencies (e.g., income-spend correlation, age-loyalty links).
2. **Robust Preprocessing Pipeline**: Handled duplicate removal, missing values imputation, outlier capping, date processing, and categorical encoding.
3. **Machine Learning Models**: Fitted and evaluated **K-Means**, **DBSCAN**, and **Agglomerative Hierarchical Clustering**.
4. **Diagnostic Metrics**: Determined the optimal cluster size using the **Elbow Method** and **Silhouette Score**.
5. **Interactive Dashboard**: Designed a dual-mode (Light/Dark) Streamlit interface featuring dynamic dashboard filters, detailed segment summaries, marketing copies, and a searchable customer profile lookup.

---

## ⚙️ Repository Structure

```
d:\project\
├── dataset\
│   └── generate_data.py          # Script to generate realistic retail customer dataset
├── notebooks\
│   └── customer_segmentation.ipynb  # Comprehensive EDA and ML experiments notebook
├── preprocessing.py               # Cleaning, scaling, and feature engineering module
├── segmentation.py                # Machine learning clustering & profiling algorithms
├── visualization.py               # Reusable interactive Plotly charts
├── dashboard.py                   # Streamlit dashboard layout & sidebar navigation
├── app.py                         # Streamlit entry point
├── requirements.txt               # Project dependencies
└── README.md                      # Detailed project documentation
```

---

## 📊 Dataset Features

The dataset models typical retail e-commerce variables:
* **Customer ID**: Unique identifier.
* **Age & Gender**: Demographic profile.
* **Annual Income**: Yearly income (USD).
* **Occupation, Education, Marital Status & City**: Demographic groupings.
* **Purchase Frequency**: Orders placed per year.
* **Total Purchase Amount**: Cumulative spending per year (USD).
* **Average Order Value**: Average spend per order.
* **Product Category**: Favorite/most-purchased category (Electronics, Apparel, etc.).
* **Last Purchase Date**: Recency tracking.
* **Loyalty Score**: Business loyalty rating (1-100).
* **Online Shopping Frequency**: Monthly web orders.
* **Preferred Payment Method**: Payment gateway choice.

---

## 🤖 Machine Learning Workflow

1. **Dimensionality Reduction**: Visualized high-dimensional features by projecting them into 2D space using **PCA** (preserving maximum variance).
2. **Clustering Models**:
   * **K-Means Clustering**: The core partitioning model. Optimal $K=5$ clusters were determined.
   * **Agglomerative Clustering**: Used to confirm group density trees and linkages.
   * **DBSCAN**: Used to analyze density-based groupings and identify outlier records (noise).
3. **Hyperparameter Optimization**:
   * **Elbow Curve**: Evaluated within-cluster sum of squares (inertia) from $k=2$ to $k=8$.
   * **Silhouette Analysis**: Calculated average silhouette width across clusters to maximize separation.

---

## 🎯 Identified Customer Personas & Marketing Recommendations

Our model successfully isolates five distinct, high-value business personas:

### 1. 🟢 Premium Customers (Emerald Green)
* **Profile**: Middle-aged, high income, high lifetime spending, high loyalty scores. Frequent shoppers of **Electronics** and premium home categories.
* **Strategic Playbook**: Establish exclusive VIP tiers, early product access, high-touch customer support, and customized reward cards.
* **Cross-Selling**: Offer premium accessory bundles, luxury warranty upgrades.

### 2. 🔴 Budget Shoppers (Coral Red)
* **Profile**: Younger to middle-aged, low-to-moderate income, low purchase values, buy primarily during sales.
* **Strategic Playbook**: Push standard coupons, clearance sales, and value-packed bundles.
* **Cross-Selling**: Suggest low-cost add-ons at checkout.

### 3. 🔵 Occasional Buyers (Royal Blue)
* **Profile**: Older demographic, high income, low shopping frequency, low online shopping intensity. Prefer in-store visits.
* **Strategic Playbook**: Send printed catalogs, direct mailers, invite to in-store events.
* **Retention**: Deploy re-engagement emails after long inactivity with straightforward, high-value discount codes.

### 4. 🟣 New / High-Value Tech Shoppers (Tech Purple)
* **Profile**: Young (Gen Z/Millennial), moderate income, very high online shopping frequency, impulsive buyers of **Electronics** and **Apparel**.
* **Strategic Playbook**: Influence through social channels (Instagram, TikTok), flash sales, app push notifications, and gamification.
* **Retention**: Free-shipping thresholds, referral bonuses.

### 5. 🟡 Regular Value Seekers (Amber Gold)
* **Profile**: Steady middle-aged group, average income, moderate purchase frequency. The bedrock of predictable monthly sales.
* **Strategic Playbook**: Standard points-based rewards program, targeted email reminders.
* **Cross-Selling**: Promote popular mid-tier products matching past category views.

---

## 🚀 Setup & Execution Guide

### Prerequisite: Python Installation
Ensure you have Python 3.9+ installed on your computer.

### Step 1: Install Dependencies
Open your command terminal inside the project directory and run:
```bash
pip install -r requirements.txt
```

### Step 2: Generate the Dataset
Run the data generator script to synthesize the raw customer database:
```bash
python dataset/generate_data.py
```
This generates `dataset/customer_data.csv`.

### Step 3: Run the Streamlit Dashboard
Launch the interactive analytical dashboard:
```bash
streamlit run app.py
```
The application will automatically open in your default browser at `http://localhost:8501`.

---

## 📈 Power BI Integration

To extend this analysis in Power BI:
1. Export the labeled dataset by clicking the **Download Clustered Dataset (CSV)** button in the **Export & Reports** tab of the dashboard.
2. In Power BI Desktop, click **Get Data** -> **Text/CSV**, and select `customer_segments_labeled.csv`.
3. Create charts:
   * **Donut Chart**: `Segment Name` as Legend, `Customer ID` (Count) as Value to show segment size.
   * **Scatter Plot**: `Annual Income` (X-axis) vs `Total Purchase Amount` (Y-axis), colored by `Segment Name`.
   * **Treemap**: `Preferred Payment Method` grouped by count of `Customer ID`.
