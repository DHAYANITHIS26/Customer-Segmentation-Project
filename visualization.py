import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

# Premium Color Palette for Segments
SEGMENT_COLORS = {
    "Premium Customers": "#10B981",       # Emerald Green
    "Budget Shoppers": "#EF4444",          # Coral Red
    "Occasional Buyers": "#3B82F6",         # Royal Blue
    "New / High-Value Tech Shoppers": "#8B5CF6", # Tech Purple
    "Regular Value Seekers": "#F59E0B"      # Amber Gold
}

# General modern layout update helper
def update_layout_theme(fig, title_text, dark_mode=False):
    bg_color = "#1E293B" if dark_mode else "#FFFFFF"
    paper_color = "#111827" if dark_mode else "#F8FAFC"
    font_color = "#F1F5F9" if dark_mode else "#1E293B"
    grid_color = "#334155" if dark_mode else "#E2E8F0"
    
    fig.update_layout(
        title={
            'text': f"<b>{title_text}</b>",
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center',
            'yanchor': 'top',
            'font': {'size': 16, 'color': font_color}
        },
        paper_bgcolor=paper_color,
        plot_bgcolor=bg_color,
        font=dict(family="Inter, Roboto, sans-serif", size=12, color=font_color),
        margin=dict(l=40, r=40, t=60, b=40),
        xaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color),
        yaxis=dict(gridcolor=grid_color, zerolinecolor=grid_color)
    )
    return fig

def plot_elbow_curve(k_values, inertias, dark_mode=False):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=k_values, y=inertias,
        mode='lines+markers',
        line=dict(color='#3B82F6', width=3),
        marker=dict(size=8, color='#1D4ED8')
    ))
    fig.update_layout(
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Within-Cluster Sum of Squares (Inertia)",
        xaxis=dict(tickmode='linear', tick0=1, dtick=1)
    )
    return update_layout_theme(fig, "Elbow Method for Optimal Clusters", dark_mode)

def plot_silhouette_scores(k_values, scores, dark_mode=False):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=k_values, y=scores,
        marker_color='#8B5CF6',
        opacity=0.85
    ))
    fig.update_layout(
        xaxis_title="Number of Clusters (k)",
        yaxis_title="Silhouette Score",
        xaxis=dict(tickmode='linear', tick0=1, dtick=1)
    )
    return update_layout_theme(fig, "Silhouette Score Analysis", dark_mode)

def plot_pca_clusters(pca_df, label_col="Segment Name", dark_mode=False):
    # Ensure correct color map
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in pca_df[label_col].unique()}
    
    fig = px.scatter(
        pca_df, x="PCA1", y="PCA2",
        color=label_col,
        color_discrete_map=color_map,
        hover_data=["Age", "Annual Income", "Total Purchase Amount"],
        opacity=0.75
    )
    fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color='white')))
    fig.update_layout(
        xaxis_title="PCA Component 1",
        yaxis_title="PCA Component 2"
    )
    return update_layout_theme(fig, "Customer Segments PCA 2D Scatter Plot", dark_mode)

def plot_income_spending_scatter(df, label_col="Segment Name", dark_mode=False):
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in df[label_col].unique()}
    
    fig = px.scatter(
        df, x="Annual Income", y="Total Purchase Amount",
        color=label_col,
        color_discrete_map=color_map,
        size="Loyalty Score",
        hover_name="Customer ID",
        hover_data=["Age", "Purchase Frequency"],
        opacity=0.8
    )
    fig.update_layout(
        xaxis_title="Annual Income (₹)",
        yaxis_title="Total Purchase Amount (₹)"
    )
    return update_layout_theme(fig, "Annual Income vs. Total Spend (Size = Loyalty)", dark_mode)

def plot_segment_sizes(df, label_col="Segment Name", dark_mode=False):
    counts = df[label_col].value_counts().reset_index()
    counts.columns = [label_col, "Count"]
    counts["Percentage"] = (counts["Count"] / len(df)) * 100
    
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in counts[label_col]}
    
    fig = px.pie(
        counts, names=label_col, values="Count",
        color=label_col,
        color_discrete_map=color_map,
        hole=0.4,
        hover_data=["Percentage"]
    )
    fig.update_traces(textposition='inside', textinfo='percent+label')
    return update_layout_theme(fig, "Customer Segment Distribution", dark_mode)

def plot_revenue_by_segment(df, label_col="Segment Name", dark_mode=False):
    rev = df.groupby(label_col)["Total Purchase Amount"].sum().reset_index()
    rev = rev.sort_values(by="Total Purchase Amount", ascending=False)
    
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in rev[label_col]}
    
    fig = px.bar(
        rev, x=label_col, y="Total Purchase Amount",
        color=label_col,
        color_discrete_map=color_map,
        text_auto='.2s'
    )
    fig.update_layout(
        xaxis_title="Customer Segment",
        yaxis_title="Total Revenue (₹)",
        showlegend=False
    )
    return update_layout_theme(fig, "Total Revenue Contribution by Segment", dark_mode)

def plot_bubble_segments(profiles, dark_mode=False):
    # profiles index should be Segment Name
    profiles_reset = profiles.reset_index()
    segment_col = "Segment Name" if "Segment Name" in profiles_reset.columns else "Cluster"
    
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in profiles_reset[segment_col]}
    
    fig = px.scatter(
        profiles_reset,
        x="Annual Income",
        y="Total Purchase Amount",
        size="Cluster Size",
        color=segment_col,
        color_discrete_map=color_map,
        hover_name=segment_col,
        hover_data=["Age", "Purchase Frequency", "Loyalty Score"],
        size_max=50
    )
    fig.update_layout(
        xaxis_title="Average Annual Income (₹)",
        yaxis_title="Average Total Purchase Amount (₹)"
    )
    return update_layout_theme(fig, "Segment Positioning Analysis (Bubble size = Size)", dark_mode)

def plot_correlation_heatmap(df, dark_mode=False):
    # Select numerical features
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr()
    
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.columns,
        colorscale='Viridis',
        zmin=-1, zmax=1,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        hoverongaps=False
    ))
    return update_layout_theme(fig, "Feature Correlation Heatmap", dark_mode)

def plot_categorical_distribution(df, col, dark_mode=False):
    counts = df[col].value_counts().reset_index()
    counts.columns = [col, "Count"]
    
    fig = px.bar(
        counts, x=col, y="Count",
        color=col,
        color_discrete_sequence=px.colors.qualitative.Safe,
        text_auto=True
    )
    fig.update_layout(xaxis_title=col, yaxis_title="Number of Customers", showlegend=False)
    return update_layout_theme(fig, f"Distribution of {col}", dark_mode)

def plot_age_distribution_by_segment(df, label_col="Segment Name", dark_mode=False):
    color_map = {name: SEGMENT_COLORS.get(name, "#64748B") for name in df[label_col].unique()}
    
    fig = px.box(
        df, x=label_col, y="Age",
        color=label_col,
        color_discrete_map=color_map
    )
    fig.update_layout(xaxis_title="Customer Segment", yaxis_title="Age", showlegend=False)
    return update_layout_theme(fig, "Age Distribution across Segments", dark_mode)

def plot_product_preference_by_segment(df, label_col="Segment Name", dark_mode=False):
    grouped = df.groupby([label_col, "Product Category"]).size().reset_index(name="Count")
    
    fig = px.bar(
        grouped, x="Product Category", y="Count",
        color=label_col,
        color_discrete_map=SEGMENT_COLORS,
        barmode="group",
        text_auto=True
    )
    fig.update_layout(xaxis_title="Product Category", yaxis_title="Purchase Count")
    return update_layout_theme(fig, "Product Category Preferences by Segment", dark_mode)
