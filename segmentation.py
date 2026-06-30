import pandas as pd
import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as sch
import os
import pickle

def run_elbow_silhouette(scaled_df, max_k=10):
    k_range = range(2, max_k + 1)
    inertias = []
    silhouettes = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(scaled_df)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(scaled_df, labels))
        
    return list(k_range), inertias, silhouettes

def run_kmeans(scaled_df, n_clusters=5):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(scaled_df)
    return kmeans, labels

def run_dbscan(scaled_df, eps=2.0, min_samples=5):
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    labels = dbscan.fit_predict(scaled_df)
    return dbscan, labels

def run_hierarchical(scaled_df, n_clusters=5):
    agg = AgglomerativeClustering(n_clusters=n_clusters)
    labels = agg.fit_predict(scaled_df)
    return agg, labels

def run_pca(scaled_df, n_components=2):
    pca = PCA(n_components=n_components, random_state=42)
    pca_result = pca.fit_transform(scaled_df)
    cols = [f"PCA{i+1}" for i in range(n_components)]
    pca_df = pd.DataFrame(pca_result, columns=cols, index=scaled_df.index)
    pca_df["Explained Variance Ratio"] = sum(pca.explained_variance_ratio_)
    return pca, pca_df

def profile_clusters(cleaned_df, labels):
    df_copy = cleaned_df.copy()
    df_copy["Cluster"] = labels
    
    # Calculate numeric statistics
    numeric_cols = df_copy.select_dtypes(include=[np.number]).columns.tolist()
    if "Customer ID" in numeric_cols:
        numeric_cols.remove("Customer ID")
        
    profiles = df_copy.groupby("Cluster")[numeric_cols].mean()
    profiles["Cluster Size"] = df_copy.groupby("Cluster").size()
    profiles["Cluster Share (%)"] = (profiles["Cluster Size"] / len(df_copy)) * 100
    
    # Calculate dominant categorical values
    cat_cols = df_copy.select_dtypes(include=["object", "category"]).columns.tolist()
    if "Customer ID" in cat_cols:
        cat_cols.remove("Customer ID")
    if "Last Purchase Date" in cat_cols:
        cat_cols.remove("Last Purchase Date")
        
    for col in cat_cols:
        # For each cluster, find the mode (most common value)
        mode_series = df_copy.groupby("Cluster")[col].agg(lambda x: x.mode().iloc[0] if not x.mode().empty else "N/A")
        profiles[f"Top {col}"] = mode_series
        
    return profiles.round(2)

def generate_cluster_names(profiles):
    """
    Generate meaningful business names for clusters based on their relative profiles.
    1. Premium High-Spenders: Cluster with the highest average Total Purchase Amount.
    2. Budget Shoppers: Cluster with the lowest average Total Purchase Amount.
    3. From the remaining clusters:
       - Tech-Savvy Young Buyers: Lowest average age (or highest online shopping frequency).
       - Loyal Occasional Buyers: Highest average age.
       - Regular Value Seekers: The remaining one.
    """
    n_clusters = len(profiles)
    names_map = {}
    
    if n_clusters < 3:
        # Fallback names for small cluster sizes
        for i in range(n_clusters):
            names_map[i] = f"Segment {i+1}"
        return names_map
        
    # Get cluster IDs sorted by average Total Purchase Amount
    sorted_by_spend = profiles["Total Purchase Amount"].sort_values(ascending=False).index.tolist()
    
    premium_cluster = sorted_by_spend[0]
    budget_cluster = sorted_by_spend[-1]
    
    remaining = [c for c in sorted_by_spend if c not in (premium_cluster, budget_cluster)]
    
    # Find the youngest and oldest in remaining
    remaining_ages = profiles.loc[remaining, "Age"]
    oldest_cluster = remaining_ages.idxmax()
    youngest_cluster = remaining_ages.idxmin()
    
    # The leftover is Regular Value Seekers
    regular_cluster = [c for c in remaining if c not in (oldest_cluster, youngest_cluster)]
    
    names_map[premium_cluster] = "Premium Customers"
    names_map[budget_cluster] = "Budget Shoppers"
    names_map[oldest_cluster] = "Occasional Buyers"
    names_map[youngest_cluster] = "New / High-Value Tech Shoppers"
    
    if regular_cluster:
        names_map[regular_cluster[0]] = "Regular Value Seekers"
    else:
        # If n_clusters was 4
        pass
        
    # If there are any other clusters (e.g. if n_clusters > 5), label them generic
    for i in range(n_clusters):
        if i not in names_map:
            names_map[i] = f"Value Segment {i+1}"
            
    return names_map

def generate_business_recommendations(profile_row, segment_name):
    """
    Generates marketing copy and recommendations based on segment profile.
    """
    recommendations = {
        "Premium Customers": {
            "Description": "High income, high spending, high loyalty scores. These are your most valuable customers who buy frequently and spend heavily on Electronics and premium categories.",
            "Marketing Strategy": "Exclusive VIP loyalty programs, early access to new product launches, dedicated customer service, and premium tier upgrades.",
            "Cross-Selling": "Offer high-end accessories, personal tech styling, or multi-device bundle discounts.",
            "Retention Strategy": "High-touch relationship management. Solve support tickets immediately and offer personalized birthday rewards."
        },
        "Budget Shoppers": {
            "Description": "Lower income brackets, smaller purchase values, and lower loyalty scores. They are highly price-sensitive and buy occasionally, mostly during sales.",
            "Marketing Strategy": "Discounts, coupons, BOGO (Buy One Get One) deals, and value-packed bundles.",
            "Cross-Selling": "Suggest low-cost add-ons at checkout, basic subscription packages, or generic-brand alternatives.",
            "Retention Strategy": "Targeted email newsletters highlighting weekly sales and promotions to keep them engaged without spending on branding."
        },
        "Occasional Buyers": {
            "Description": "Older demographic with high incomes but low shopping frequencies. They prefer in-store shopping and value quality but don't buy online much.",
            "Marketing Strategy": "Direct mail campaigns, in-store events, personal shopper invites, and printed catalogs.",
            "Cross-Selling": "High-quality home goods, books, and wellness products matching their preferences.",
            "Retention Strategy": "Send targeted re-engagement campaigns after long periods of inactivity, with a simple, high-value discount code."
        },
        "New / High-Value Tech Shoppers": {
            "Description": "Young, highly tech-savvy demographic. They have moderate incomes, very high online shopping frequency, and make impulsive, frequent purchases.",
            "Marketing Strategy": "Social media influencer marketing (Instagram, TikTok), mobile app push notifications, flash sales, and gamified shopping experiences.",
            "Cross-Selling": "Trending products, fast-fashion apparel, viral beauty gadgets, and electronic accessories.",
            "Retention Strategy": "Engaging app loyalty features, referral bonuses, and free shipping thresholds."
        },
        "Regular Value Seekers": {
            "Description": "Middle-aged customers with average income and steady, moderate spending. They represent the backbone of steady daily sales.",
            "Marketing Strategy": "Standard points-based loyalty program, product recommendations based on browsing history, and seasonal sales.",
            "Cross-Selling": "Cross-sell popular mid-tier products in Apparel, Home, and Books.",
            "Retention Strategy": "Provide consistent quality, standard reminders about points expiration, and customer feedback surveys."
        }
    }
    
    # Return recommendations for segment or fallback generic
    default_rec = {
        "Description": f"A balanced consumer group with moderate spending levels. Average Age: {profile_row.get('Age', 'N/A')}, Average Income: ₹{profile_row.get('Annual Income', 'N/A')}.",
        "Marketing Strategy": "Standard promotional emails and engagement campaigns.",
        "Cross-Selling": "Promote best-selling items across categories.",
        "Retention Strategy": "Send periodic surveys and discount codes on anniversaries."
    }
    
    return recommendations.get(segment_name, default_rec)
