import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
import pickle
import os

class CustomerPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.numerical_cols = [
            "Age", "Annual Income", "Purchase Frequency", 
            "Total Purchase Amount", "Average Order Value", 
            "Loyalty Score", "Online Shopping Frequency",
            "Recency" # Engineered feature
        ]
        self.categorical_cols = [
            "Gender", "Occupation", "Marital Status", 
            "Education", "City", "Product Category", 
            "Preferred Payment Method"
        ]
        self.is_fit = False
        self.imputers = {}
        self.medians = {}
        
    def fit_transform(self, df):
        # 1. Copy dataframe
        data = df.copy()
        
        # 2. Handle duplicates
        data = data.drop_duplicates()
        
        # 3. Impute missing values
        # We manually impute so we can store the values for deployment
        for col in ["Annual Income", "Loyalty Score"]:
            self.medians[col] = data[col].median()
            data[col] = data[col].fillna(self.medians[col])
            
        # 4. Feature Engineering
        data = self._engineer_features(data)
        
        # 5. Outlier treatment (Capping at 1.5 * IQR)
        data = self._treat_outliers(data)
        
        # 6. Fit & Transform scaling for numerical columns
        scaled_numerical = self.scaler.fit_transform(data[self.numerical_cols])
        scaled_num_df = pd.DataFrame(scaled_numerical, columns=self.numerical_cols, index=data.index)
        
        # 7. One-Hot Encoding for categorical variables
        # We'll use pandas get_dummies but keep a reference of columns for consistency
        encoded_cats = pd.get_dummies(data[self.categorical_cols], drop_first=False)
        self.encoded_columns = encoded_cats.columns.tolist()
        
        # Combine scaled numericals and encoded categoricals
        processed_df = pd.concat([scaled_num_df, encoded_cats], axis=1)
        
        self.is_fit = True
        return processed_df, data

    def transform(self, df):
        if not self.is_fit:
            raise ValueError("Preprocessor has not been fitted yet.")
            
        data = df.copy()
        
        # Impute missing values using fitted medians
        for col in ["Annual Income", "Loyalty Score"]:
            data[col] = data[col].fillna(self.medians[col])
            
        # Feature Engineering
        data = self._engineer_features(data)
        
        # Outlier treatment (Capping based on training boundaries if strictly deploying,
        # but capping with local IQR for simplicity in this dataset is also fine. We'll do capping)
        data = self._treat_outliers(data)
        
        # Scale numericals
        scaled_numerical = self.scaler.transform(data[self.numerical_cols])
        scaled_num_df = pd.DataFrame(scaled_numerical, columns=self.numerical_cols, index=data.index)
        
        # Encode categoricals and align columns
        encoded_cats = pd.get_dummies(data[self.categorical_cols], drop_first=False)
        # Reindex to match the fitted columns, filling missing with 0
        encoded_cats = encoded_cats.reindex(columns=self.encoded_columns, fill_value=0)
        
        processed_df = pd.concat([scaled_num_df, encoded_cats], axis=1)
        return processed_df, data

    def _engineer_features(self, data):
        # Days since last purchase (Recency)
        data["Last Purchase Date"] = pd.to_datetime(data["Last Purchase Date"])
        ref_date = data["Last Purchase Date"].max() + pd.Timedelta(days=1)
        data["Recency"] = (ref_date - data["Last Purchase Date"]).dt.days
        
        # Spend to Income Ratio
        data["Spend_Income_Ratio"] = data["Total Purchase Amount"] / (data["Annual Income"] + 1)
        
        # Online Shopping Intensity: ratio of online shop frequency to total monthly purchase frequency
        # purchase frequency is yearly, so monthly purchase frequency is purchase_frequency / 12
        monthly_purchase_freq = data["Purchase Frequency"] / 12.0
        data["Online_Shopping_Ratio"] = data["Online Shopping Frequency"] / (monthly_purchase_freq + 0.1)
        
        # Note: We add Recency to numerical_cols, but we don't scale ratio columns unless we want to include them in clustering.
        # We can add them to numerical columns if we want the models to use them.
        # Let's check: the user requested to normalize numerical features. We'll stick to our standard numerical_cols list.
        return data
        
    def _treat_outliers(self, data):
        # We cap outliers at 1.5 * IQR for the clustering features
        for col in self.numerical_cols:
            if col in data.columns:
                q1 = data[col].quantile(0.25)
                q3 = data[col].quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                data[col] = np.clip(data[col], lower_bound, upper_bound)
        return data

    def save(self, filepath):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, "wb") as f:
            pickle.dump(self, f)
            
    @staticmethod
    def load(filepath):
        with open(filepath, "rb") as f:
            return pickle.load(f)
