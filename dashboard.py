import streamlit as st
import pandas as pd
import numpy as np
import os
import io
from preprocessing import CustomerPreprocessor
import segmentation as seg_ml
import visualization as vis
import plotly.express as px
import plotly.graph_objects as go

# Streamlit Page Config
st.set_page_config(
    page_title="Customer Segmentation Analytics Dashboard",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Premium CSS Injection
def inject_custom_css(dark_mode):
    if dark_mode:
        bg_card = "#1E293B"
        border_card = "#334155"
        text_color = "#F1F5F9"
        accent_color = "#10B981"
        subtext_color = "#94A3B8"
    else:
        bg_card = "#FFFFFF"
        border_card = "#E2E8F0"
        text_color = "#1E293B"
        accent_color = "#059669"
        subtext_color = "#64748B"
        
    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
    }}
    
    /* Styled KPI Cards */
    .kpi-card {{
        background-color: {bg_card};
        border: 1px solid {border_card};
        border-radius: 12px;
        padding: 20px;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
        text-align: center;
        margin-bottom: 10px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1), 0 4px 6px -2px rgba(0, 0, 0, 0.05);
    }}
    .kpi-title {{
        font-size: 14px;
        font-weight: 600;
        color: {subtext_color};
        text-transform: uppercase;
        margin-bottom: 6px;
        letter-spacing: 0.5px;
    }}
    .kpi-value {{
        font-size: 28px;
        font-weight: 700;
        color: {text_color};
        margin-bottom: 4px;
    }}
    .kpi-desc {{
        font-size: 11px;
        color: {accent_color};
    }}
    
    /* Sidebar styling */
    .css-1d391kg {{
        background-color: #0F172A;
    }}
    
    /* Center aligning titles */
    .section-header {{
        font-size: 24px;
        font-weight: 700;
        margin-top: 20px;
        margin-bottom: 20px;
        color: {text_color};
        border-left: 5px solid {accent_color};
        padding-left: 12px;
    }}
    
    /* Segment pill tags */
    .segment-tag {{
        display: inline-block;
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
        margin-right: 6px;
        color: white;
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)

# Helper function to load data
@st.cache_data
def load_raw_data(data_path):
    if not os.path.exists(data_path):
        from dataset.generate_data import generate_customer_data
        df = generate_customer_data(n_samples=1500)
        os.makedirs(os.path.dirname(data_path), exist_ok=True)
        df.to_csv(data_path, index=False)
    return pd.read_csv(data_path)

def main():
    # File Path
    data_path = os.path.join("dataset", "customer_data.csv")
    
    # Load raw dataset
    df_raw = load_raw_data(data_path)
    
    # Sidebar Navigation & Filters
    st.sidebar.image("https://cdn-icons-png.flaticon.com/512/3135/3135715.png", width=80)
    st.sidebar.title("Customer ML Analytics")
    
    # Navigation
    menu = st.sidebar.radio(
        "Navigation Menu",
        ["📊 Overview Dashboard", "🤖 Machine Learning & Clustering", "🎯 Segment Insights & Strategy", "🔍 Customer Profile Search", "📥 Export & Reports"]
    )
    
    # Theme configuration
    dark_mode = st.sidebar.checkbox("🌙 Enable Dark Mode Charts", value=True)
    inject_custom_css(dark_mode)
    
    # Apply standard caching for ML calculations
    @st.cache_resource
    def run_preprocessing_pipeline(_preprocessor, df):
        return _preprocessor.fit_transform(df)
        
    # Preprocessing
    preprocessor = CustomerPreprocessor()
    df_processed, df_clean = run_preprocessing_pipeline(preprocessor, df_raw)
    
    # Interactive Filters (Applied to Overview Dashboard & Profiling)
    st.sidebar.header("Global Filters")
    selected_cities = st.sidebar.multiselect("Filter by City", options=df_clean["City"].unique(), default=df_clean["City"].unique())
    selected_genders = st.sidebar.multiselect("Filter by Gender", options=df_clean["Gender"].unique(), default=df_clean["Gender"].unique())
    selected_categories = st.sidebar.multiselect("Filter by Category Preference", options=df_clean["Product Category"].unique(), default=df_clean["Product Category"].unique())
    
    # Apply filter masks
    filter_mask = (
        df_clean["City"].isin(selected_cities) &
        df_clean["Gender"].isin(selected_genders) &
        df_clean["Product Category"].isin(selected_categories)
    )
    df_filtered = df_clean[filter_mask]
    df_processed_filtered = df_processed[filter_mask]
    
    if df_filtered.empty:
        st.warning("⚠️ No records match the selected filters. Please expand your selection.")
        return
        
    # Default model settings in session state
    if "n_clusters" not in st.session_state:
        st.session_state.n_clusters = 5
        
    # Standard ML clustering on filtered/selected data
    # (For stability of cluster definitions, it's best to fit on all clean data, then filter)
    @st.cache_data
    def compute_ml_clusters(n_clusters):
        kmeans, kmeans_labels = seg_ml.run_kmeans(df_processed, n_clusters=n_clusters)
        pca, pca_df = seg_ml.run_pca(df_processed, n_components=2)
        profiles = seg_ml.profile_clusters(df_clean, kmeans_labels)
        names_map = seg_ml.generate_cluster_names(profiles)
        
        # Add labels to clean df
        df_labeled = df_clean.copy()
        df_labeled["Cluster"] = kmeans_labels
        df_labeled["Segment Name"] = df_labeled["Cluster"].map(names_map)
        
        # Add labels and metadata to PCA
        pca_labeled = pca_df.copy()
        pca_labeled["Cluster"] = kmeans_labels
        pca_labeled["Segment Name"] = pca_labeled["Cluster"].map(names_map)
        for col in ["Age", "Annual Income", "Total Purchase Amount", "Customer ID"]:
            pca_labeled[col] = df_clean[col]
            
        return kmeans_labels, profiles, names_map, df_labeled, pca_labeled, kmeans
        
    kmeans_labels, profiles, names_map, df_labeled, pca_labeled, kmeans_model = compute_ml_clusters(st.session_state.n_clusters)
    
    # Align labels with the filtered datasets
    df_filtered_labeled = df_labeled[filter_mask]
    pca_filtered_labeled = pca_labeled[filter_mask]

    # --- 1. OVERVIEW DASHBOARD ---
    if menu == "📊 Overview Dashboard":
        st.markdown('<div class="section-header">Executive Summary & Demographics</div>', unsafe_allow_html=True)
        
        # KPI Row
        kpi_col1, kpi_col2, kpi_col3, kpi_col4, kpi_col5 = st.columns(5)
        
        total_customers = len(df_filtered_labeled)
        total_revenue = df_filtered_labeled["Total Purchase Amount"].sum()
        avg_income = df_filtered_labeled["Annual Income"].mean()
        avg_spend = df_filtered_labeled["Total Purchase Amount"].mean()
        num_segments = len(df_filtered_labeled["Segment Name"].unique())
        
        with kpi_col1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Customers</div>
                <div class="kpi-value">{total_customers:,}</div>
                <div class="kpi-desc">Filtered Target Size</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi_col2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Revenue</div>
                <div class="kpi-value">₹{total_revenue:,.0f}</div>
                <div class="kpi-desc">Sum of purchases</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi_col3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Avg Annual Income</div>
                <div class="kpi-value">₹{avg_income:,.0f}</div>
                <div class="kpi-desc">Mean yearly household</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi_col4:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Avg Lifetime Spend</div>
                <div class="kpi-value">₹{avg_spend:,.0f}</div>
                <div class="kpi-desc">Mean per customer</div>
            </div>
            """, unsafe_allow_html=True)
            
        with kpi_col5:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-title">Total Segments</div>
                <div class="kpi-value">{num_segments}</div>
                <div class="kpi-desc">Identified profiles</div>
            </div>
            """, unsafe_allow_html=True)
            
        # Segment share & Revenue Contribution
        st.write("### Segment Share & Revenue Analysis")
        col1, col2 = st.columns(2)
        with col1:
            fig_sizes = vis.plot_segment_sizes(df_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_sizes, use_container_width=True)
        with col2:
            fig_rev = vis.plot_revenue_by_segment(df_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_rev, use_container_width=True)
            
        # Income vs Spending & Demographic boxplots
        st.write("### Income vs. Spending Relationships")
        col3, col4 = st.columns(2)
        with col3:
            fig_scatter = vis.plot_income_spending_scatter(df_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_scatter, use_container_width=True)
        with col4:
            fig_age = vis.plot_age_distribution_by_segment(df_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_age, use_container_width=True)
            
        # Product Preference & Demographic Charts
        st.write("### Behavioral & Demographic Distribution")
        col5, col6 = st.columns(2)
        with col5:
            fig_pref = vis.plot_product_preference_by_segment(df_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_pref, use_container_width=True)
        with col6:
            fig_payment = vis.plot_categorical_distribution(df_filtered_labeled, "Preferred Payment Method", dark_mode=dark_mode)
            st.plotly_chart(fig_payment, use_container_width=True)

    # --- 2. MACHINE LEARNING & CLUSTERING ---
    elif menu == "🤖 Machine Learning & Clustering":
        st.markdown('<div class="section-header">Unsupervised Learning Models & Diagnostics</div>', unsafe_allow_html=True)
        
        # Hyperparameter Selection
        st.sidebar.markdown("---")
        st.sidebar.subheader("Clustering Configuration")
        selected_k = st.sidebar.slider("Number of Clusters (K-Means)", min_value=2, max_value=8, value=st.session_state.n_clusters)
        if selected_k != st.session_state.n_clusters:
            st.session_state.n_clusters = selected_k
            st.rerun()
            
        st.write("Clustering is calculated on standard numerical features: **Age**, **Annual Income**, **Purchase Frequency**, **Total Purchase Amount**, **Average Order Value**, **Loyalty Score**, **Online Shopping Frequency**, and **Recency**.")
        
        # Tabs for metrics
        tab1, tab2, tab3 = st.tabs(["📊 Model Evaluation Curves", "🌌 PCA 2D Clustering Scatter", "🔀 Alternate Clustering comparison"])
        
        with tab1:
            col1, col2 = st.columns(2)
            # Cache the elbow curve calculation
            @st.cache_data
            def get_elbow_data():
                return seg_ml.run_elbow_silhouette(df_processed, max_k=8)
            
            k_vals, inertias, silhouettes = get_elbow_data()
            
            with col1:
                fig_elb = vis.plot_elbow_curve(k_vals, inertias, dark_mode=dark_mode)
                st.plotly_chart(fig_elb, use_container_width=True)
                st.info("💡 **Elbow Method**: Look for the point of inflection (the 'elbow') where the inertia curve starts flattening. This indicates diminishing returns on adding more clusters.")
                
            with col2:
                fig_sil = vis.plot_silhouette_scores(k_vals, silhouettes, dark_mode=dark_mode)
                st.plotly_chart(fig_sil, use_container_width=True)
                st.info("💡 **Silhouette Score**: Represents how similar a data point is to its own cluster compared to other clusters. Scores range from -1 to 1; higher values indicate better-defined clusters.")
                
        with tab2:
            st.write("### Principal Component Analysis (PCA)")
            st.write("Because the dataset contains many dimensions, PCA is used to project the data into a 2D space while preserving maximum variance. The PCA plot below displays clusters visually.")
            
            fig_pca = vis.plot_pca_clusters(pca_filtered_labeled, dark_mode=dark_mode)
            st.plotly_chart(fig_pca, use_container_width=True)
            
            explained_var = pca_labeled["Explained Variance Ratio"].iloc[0] * 100
            st.metric("Total Explained Variance (PCA 1 + PCA 2)", f"{explained_var:.1f}%")
            
        with tab3:
            st.write("### Comparison with DBSCAN and Hierarchical Clustering")
            
            comp_col1, comp_col2 = st.columns(2)
            
            with comp_col1:
                st.write("#### DBSCAN Clustering")
                eps = st.slider("DBSCAN Epsilon (eps)", min_value=0.5, max_value=4.0, value=1.5, step=0.1)
                min_samples = st.slider("DBSCAN Min Samples", min_value=2, max_value=20, value=5)
                
                # Fit DBSCAN
                db_model, db_labels = seg_ml.run_dbscan(df_processed, eps=eps, min_samples=min_samples)
                
                # Add to PCA for visualization
                pca_db = pca_labeled.copy()
                pca_db["DBSCAN Cluster"] = db_labels
                pca_db["DBSCAN Label"] = pca_db["DBSCAN Cluster"].apply(lambda x: f"Cluster {x}" if x != -1 else "Noise (Outliers)")
                
                fig_db = px.scatter(
                    pca_db[filter_mask], x="PCA1", y="PCA2",
                    color="DBSCAN Label",
                    title="DBSCAN Cluster Results (PCA Projection)",
                    color_discrete_sequence=px.colors.qualitative.Safe,
                    opacity=0.75
                )
                vis.update_layout_theme(fig_db, "DBSCAN Density-Based Cluster Results", dark_mode=dark_mode)
                st.plotly_chart(fig_db, use_container_width=True)
                
                n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
                n_noise = list(db_labels).count(-1)
                st.write(f"- **DBSCAN Clusters found:** {n_db_clusters}")
                st.write(f"- **Noise data points (outliers):** {n_noise} ({n_noise/len(db_labels)*100:.1f}%)")
                
            with comp_col2:
                st.write("#### Hierarchical Clustering (Agglomerative)")
                # Fit hierarchical
                agg_model, agg_labels = seg_ml.run_hierarchical(df_processed, n_clusters=st.session_state.n_clusters)
                
                pca_agg = pca_labeled.copy()
                pca_agg["Hierarchical Cluster"] = agg_labels
                pca_agg["Hierarchical Label"] = pca_agg["Hierarchical Cluster"].apply(lambda x: f"Cluster {x+1}")
                
                fig_agg = px.scatter(
                    pca_agg[filter_mask], x="PCA1", y="PCA2",
                    color="Hierarchical Label",
                    title="Hierarchical Cluster Results (PCA Projection)",
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                    opacity=0.75
                )
                vis.update_layout_theme(fig_agg, "Hierarchical Agglomerative Cluster Results", dark_mode=dark_mode)
                st.plotly_chart(fig_agg, use_container_width=True)
                st.write("Agglomerative clustering groups data hierarchically based on distance trees. It shows a comparable grouping pattern to K-Means.")

    # --- 3. CUSTOMER SEGMENT INSIGHTS ---
    elif menu == "🎯 Segment Insights & Strategy":
        st.markdown('<div class="section-header">Customer Segment Analysis & Business Strategy</div>', unsafe_allow_html=True)
        
        # Display Segment Bubble positioning
        st.write("### Segment Positioning (Demographics & Financial Power)")
        fig_bubble = vis.plot_bubble_segments(profiles, dark_mode=dark_mode)
        st.plotly_chart(fig_bubble, use_container_width=True)
        
        # Create segment picker
        st.subheader("Select a Segment for Deep Dive Recommendations:")
        segments_available = list(vis.SEGMENT_COLORS.keys())
        # Filter to only segments currently generated
        segments_available = [s for s in segments_available if s in df_filtered_labeled["Segment Name"].unique()]
        
        if not segments_available:
            segments_available = list(df_filtered_labeled["Segment Name"].unique())
            
        selected_seg = st.selectbox("Choose Segment:", options=segments_available)
        
        # Get details
        seg_df = df_filtered_labeled[df_filtered_labeled["Segment Name"] == selected_seg]
        seg_profile = profiles.loc[profiles.index == df_filtered_labeled[df_filtered_labeled["Segment Name"] == selected_seg]["Cluster"].iloc[0]]
        
        if seg_profile.empty:
            st.error("Cluster profile not found.")
            return
            
        row = seg_profile.iloc[0]
        recs = seg_ml.generate_business_recommendations(row, selected_seg)
        
        st.markdown(f"## 🏷️ {selected_seg}")
        
        col1, col2 = st.columns([1, 1])
        with col1:
            st.write("### 📊 Segment Metrics")
            st.write(f"- **Represented Customers:** {len(seg_df):,} ({len(seg_df)/len(df_filtered_labeled)*100:.1f}%)")
            st.write(f"- **Average Age:** {row['Age']} years")
            st.write(f"- **Average Annual Income:** ₹{row['Annual Income']:,.2f}")
            st.write(f"- **Average Lifetime Spending:** ₹{row['Total Purchase Amount']:,.2f}")
            st.write(f"- **Purchase Frequency:** {row['Purchase Frequency']} purchases/year")
            st.write(f"- **Average Order Value (AOV):** ₹{row['Average Order Value']:,.2f}")
            st.write(f"- **Average Loyalty Score:** {row['Loyalty Score']}/100")
            st.write(f"- **Online Shopping Frequency:** {row['Online Shopping Frequency']} times/month")
            
        with col2:
            st.write("### 🛍️ Behavior & Preferences")
            st.write(f"- **Preferred Product Category:** `{row.get('Top Product Category', 'N/A')}`")
            st.write(f"- **Preferred Payment Method:** `{row.get('Top Preferred Payment Method', 'N/A')}`")
            st.write(f"- **Dominant Occupation:** `{row.get('Top Occupation', 'N/A')}`")
            st.write(f"- **Dominant Marital Status:** `{row.get('Top Marital Status', 'N/A')}`")
            st.write(f"- **Dominant Education Level:** `{row.get('Top Education', 'N/A')}`")
            st.write(f"- **Dominant City:** `{row.get('Top City', 'N/A')}`")
            
        st.write("---")
        st.write("### 🧠 Automated Marketing Strategy & Insights")
        
        tab_desc, tab_mktg, tab_cross, tab_ret = st.tabs(["📝 Segment Profile Description", "🚀 Marketing Strategy", "🔄 Cross-Selling Opportunities", "🛡️ Retention Strategy"])
        
        with tab_desc:
            st.markdown(f"**Description:**\n{recs['Description']}")
        with tab_mktg:
            st.info(f"**Recommended Campaigns:**\n{recs['Marketing Strategy']}")
        with tab_cross:
            st.success(f"**Cross-Selling Ideas:**\n{recs['Cross-Selling']}")
        with tab_ret:
            st.warning(f"**Retention & Churn Risk Mitigation:**\n{recs['Retention Strategy']}")

        st.write("---")
        st.write("### 🔮 Auto-Generated Segment Classification Metrics")
        
        # Generate target recommendations for top metrics:
        # Best segment, Most Profitable, Churn risk
        best_seg = profiles["Total Purchase Amount"].idxmax()
        best_name = names_map[best_seg]
        
        churn_risk_seg = profiles.sort_values(by=["Loyalty Score", "Recency"], ascending=[True, False]).index[0]
        churn_name = names_map[churn_risk_seg]
        
        col_i1, col_i2 = st.columns(2)
        with col_i1:
            st.subheader("⭐ Top Customer Segments")
            st.write(f"🟢 **Most Profitable Segment:** `{best_name}` (Highest Average Spend: ₹{profiles.loc[best_seg, 'Total Purchase Amount']:,.2f})")
            st.write(f"🔵 **Largest Customer Pool:** `{names_map[profiles['Cluster Size'].idxmax()]}` ({profiles['Cluster Size'].max()} customers)")
        with col_i2:
            st.subheader("⚠️ Risk & Retention Warnings")
            st.write(f"🔴 **Highest Churn Risk Segment:** `{churn_name}` (Lowest Loyalty Score: {profiles.loc[churn_risk_seg, 'Loyalty Score']} & Recency: {profiles.loc[churn_risk_seg, 'Recency']:.1f} days)")
            st.write(f"🟡 **Low Value / Costly Segment:** `{names_map[profiles['Total Purchase Amount'].idxmin()]}` (Average Spend: ₹{profiles.loc[profiles['Total Purchase Amount'].idxmin(), 'Total Purchase Amount']:,.2f})")

    # --- 4. CUSTOMER PROFILE SEARCH ---
    elif menu == "🔍 Customer Profile Search":
        st.markdown('<div class="section-header">Customer Lookup & Feature Benchmarking</div>', unsafe_allow_html=True)
        
        st.write("Search for a customer by their unique ID (e.g. `CUST-0001` to `CUST-1500`) to view their cluster assignment, demographics, purchase metrics, and comparative analysis against the average values of their assigned segment.")
        
        search_id = st.text_input("Enter Customer ID:", value="CUST-0001").strip().upper()
        
        if search_id in df_labeled["Customer ID"].values:
            cust_row = df_labeled[df_labeled["Customer ID"] == search_id].iloc[0]
            cust_seg = cust_row["Segment Name"]
            cust_cluster = cust_row["Cluster"]
            
            st.markdown(f"## 👤 Profile for `{search_id}`")
            
            # Label banner
            color_hex = vis.SEGMENT_COLORS.get(cust_seg, "#64748B")
            st.markdown(f'Assigned Segment: <span class="segment-tag" style="background-color: {color_hex}">{cust_seg}</span> (Cluster ID: {cust_cluster})', unsafe_allow_html=True)
            
            st.write("")
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("### 📌 Customer Demographics")
                st.write(f"- **Age / Gender:** {cust_row['Age']} years | {cust_row['Gender']}")
                st.write(f"- **Marital Status:** {cust_row['Marital Status']}")
                st.write(f"- **Education:** {cust_row['Education']}")
                st.write(f"- **Occupation:** {cust_row['Occupation']}")
                st.write(f"- **City:** {cust_row['City']}")
                
            with col2:
                st.write("### 💳 Purchasing Behavior")
                st.write(f"- **Annual Income:** ₹{cust_row['Annual Income']:,.2f}")
                st.write(f"- **Total Spend:** ₹{cust_row['Total Purchase Amount']:,.2f}")
                st.write(f"- **Average Order Value:** ₹{cust_row['Average Order Value']:,.2f}")
                st.write(f"- **Purchase Frequency:** {cust_row['Purchase Frequency']} purchases/year")
                st.write(f"- **Loyalty Score:** {cust_row['Loyalty Score']}/100")
                st.write(f"- **Online Shopping Frequency:** {cust_row['Online Shopping Frequency']} times/month")
                st.write(f"- **Last Purchase Date:** {cust_row['Last Purchase Date']}")
                st.write(f"- **Preferred Payment Method:** {cust_row['Preferred Payment Method']}")
                st.write(f"- **Product Category Preference:** {cust_row['Product Category']}")
                
            st.write("---")
            st.write("### 📊 Customer Comparison with Segment Averages")
            
            # Gather customer numerical data and segment numerical data
            num_cols = ["Age", "Annual Income", "Purchase Frequency", "Total Purchase Amount", "Average Order Value", "Loyalty Score", "Online Shopping Frequency"]
            cust_vals = [cust_row[col] for col in num_cols]
            seg_vals = [profiles.loc[cust_cluster, col] for col in num_cols]
            
            comp_df = pd.DataFrame({
                "Metric": num_cols,
                "Customer Value": cust_vals,
                "Segment Average": seg_vals
            })
            
            # Format numbers for printing
            comp_df_display = comp_df.copy()
            comp_df_display["Customer Value"] = comp_df_display.apply(lambda r: f"₹{r['Customer Value']:,.2f}" if "Amount" in r["Metric"] or "Income" in r["Metric"] or "Value" in r["Metric"] else f"{r['Customer Value']:.1f}", axis=1)
            comp_df_display["Segment Average"] = comp_df_display.apply(lambda r: f"₹{r['Segment Average']:,.2f}" if "Amount" in r["Metric"] or "Income" in r["Metric"] or "Value" in r["Metric"] else f"{r['Segment Average']:.1f}", axis=1)
            
            col_t, col_p = st.columns([1, 1.5])
            with col_t:
                st.dataframe(comp_df_display, use_container_width=True)
                
            with col_p:
                # Plotly grouped bar chart to compare
                fig_comp = go.Figure()
                fig_comp.add_trace(go.Bar(
                    name='This Customer',
                    x=num_cols,
                    y=[cust_row[c] / profiles.loc[cust_cluster, c] for c in num_cols], # Normalized by segment average (1.0 = avg)
                    marker_color='#3B82F6'
                ))
                fig_comp.add_trace(go.Scatter(
                    name='Segment Average',
                    x=num_cols,
                    y=[1.0] * len(num_cols),
                    mode='lines',
                    line=dict(color='#EF4444', width=3, dash='dash')
                ))
                fig_comp.update_layout(
                    yaxis_title="Ratio Relative to Segment Avg (1.0 = Average)",
                    title="Customer Feature Benchmarking (Relative to Segment Average)",
                    barmode='group'
                )
                vis.update_layout_theme(fig_comp, "Customer Feature Comparison Benchmark", dark_mode=dark_mode)
                st.plotly_chart(fig_comp, use_container_width=True)
        else:
            st.error(f"❌ Customer ID `{search_id}` not found in the dataset. Please enter a valid ID (e.g. `CUST-0001` to `CUST-1500`).")

    # --- 5. EXPORT & REPORTS ---
    elif menu == "📥 Export & Reports":
        st.markdown('<div class="section-header">Download Reports & Segmented Datasets</div>', unsafe_allow_html=True)
        
        st.write("Export processed and clustered customer profiles as a CSV file for import into BI platforms (like Power BI, Tableau) or download a textual summary report of the segment profiles and strategies.")
        
        # Download customer dataset
        st.subheader("1. Download Clustered Customer Dataset")
        st.write(f"The file contains all raw information with additional columns: `Cluster` (0-{st.session_state.n_clusters-1}) and `Segment Name` (Premium, Budget, etc.).")
        
        # Create CSV buffer
        csv_buffer = io.StringIO()
        df_filtered_labeled.to_csv(csv_buffer, index=False)
        csv_data = csv_buffer.getvalue()
        
        st.download_button(
            label="💾 Download Clustered Dataset (CSV)",
            data=csv_data,
            file_name="customer_segments_labeled.csv",
            mime="text/csv"
        )
        
        st.write("---")
        st.subheader("2. Download Strategic Business Insights Report")
        st.write("Generate and download a comprehensive text-based report containing detailed cluster sizes, averages, dominant features, and personalized marketing recommendations for all segments.")
        
        # Generate TXT Report
        report_text = f"""========================================================================
CUSTOMER SEGMENTATION STRATEGIC ANALYSIS REPORT
Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}
Number of Segment Clusters: {st.session_state.n_clusters}
========================================================================

SUMMARY METRICS:
- Total Customers analyzed: {len(df_filtered_labeled):,}
- Total Lifetime Revenue: ₹{df_filtered_labeled['Total Purchase Amount'].sum():,.2f}
- Avg Annual Income: ₹{df_filtered_labeled['Annual Income'].mean():,.2f}
- Avg Customer Lifetime Spend: ₹{df_filtered_labeled['Total Purchase Amount'].mean():,.2f}

------------------------------------------------------------------------
SEGMENT PROFILES & RECOMMENDATIONS
------------------------------------------------------------------------
"""
        
        for name in df_filtered_labeled["Segment Name"].unique():
            seg_cluster = df_filtered_labeled[df_filtered_labeled["Segment Name"] == name]["Cluster"].iloc[0]
            row = profiles.loc[seg_cluster]
            recs = seg_ml.generate_business_recommendations(row, name)
            
            report_text += f"""
Segment: {name} (Cluster {seg_cluster})
--------------------------------------------------
* Size: {profiles.loc[seg_cluster, 'Cluster Size']:,} customers ({profiles.loc[seg_cluster, 'Cluster Share (%)']:.1f}%)
* Average Age: {row['Age']} years
* Average Annual Income: ₹{row['Annual Income']:,.2f}
* Average Spend: ₹{row['Total Purchase Amount']:,.2f}
* Purchase Frequency: {row['Purchase Frequency']} purchases/year
* Average Order Value: ₹{row['Average Order Value']:,.2f}
* Average Loyalty Score: {row['Loyalty Score']}/100
* Preferred Category: {row.get('Top Product Category', 'N/A')}
* Preferred Payment: {row.get('Top Preferred Payment Method', 'N/A')}

Description:
{recs['Description']}

Recommended Marketing Campaigns:
{recs['Marketing Strategy']}

Cross-Selling Opportunities:
{recs['Cross-Selling']}

Retention & Churn Risk Mitigation:
{recs['Retention Strategy']}
--------------------------------------------------
"""
        
        st.download_button(
            label="📄 Download Business Insights Report (TXT)",
            data=report_text,
            file_name="customer_segmentation_insights_report.txt",
            mime="text/plain"
        )
        
        st.write("---")
        st.subheader("3. Power BI / BI Integration Guide")
        st.markdown("""
        To build a Power BI dashboard using this data:
        1. Click the **Download Clustered Dataset (CSV)** button above.
        2. Open Power BI Desktop, select **Get Data** -> **Text/CSV**, and load `customer_segments_labeled.csv`.
        3. Create visualizations using the `Segment Name` and `Cluster` columns as dimensions:
           - **Donut Chart**: `Segment Name` as Legend, `Customer ID` (Count) as Values.
           - **Clustered Column Chart**: `Segment Name` on X-Axis, `Total Purchase Amount` (Sum) on Y-Axis.
           - **Scatter Plot**: `Annual Income` on X-Axis, `Total Purchase Amount` on Y-Axis, legend by `Segment Name`.
           - **Multi-row Cards**: display average of `Loyalty Score`, `Age`, `Purchase Frequency` filtered by segment.
        """)

if __name__ == "__main__":
    main()
