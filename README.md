import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

class CustomerRetentionAnalysis:
    """
    Comprehensive customer retention analysis framework
    """
    
    def __init__(self, df):
        """Initialize with customer data"""
        self.df = df.copy()
        self.df['transaction_date'] = pd.to_datetime(self.df['transaction_date'])
        self.df['cohort_month'] = self.df['transaction_date'].dt.to_period('M')
        
    def calculate_retention_rate(self):
        """Calculate retention rate over time"""
        cohort_data = self.df.groupby(['cohort_month', 'customer_id']).size().reset_index()
        cohort_size = cohort_data.groupby('cohort_month').size()
        
        cohort_matrix = self.df.groupby(['cohort_month', 'customer_id']).size().unstack(fill_value=0)
        retention_matrix = cohort_matrix.divide(cohort_size, axis=0)
        
        return retention_matrix
    
    def cohort_analysis(self):
        """Perform cohort analysis"""
        # Create cohort table
        self.df['cohort_month'] = self.df.groupby('customer_id')['transaction_date'].transform('min').dt.to_period('M')
        self.df['transaction_month'] = self.df['transaction_date'].dt.to_period('M')
        
        # Calculate difference in months
        self.df['cohort_age'] = (self.df['transaction_month'] - self.df['cohort_month']).apply(lambda x: x.n if x != 'NaT' else 0)
        
        # Create cohort table
        cohort_data = self.df.groupby(['cohort_month', 'cohort_age']).agg({
            'customer_id': 'nunique',
            'transaction_amount': 'sum'
        }).reset_index()
        
        cohort_pivot = cohort_data.pivot_table(
            index='cohort_month',
            columns='cohort_age',
            values='customer_id'
        )
        
        return cohort_pivot
    
    def calculate_churn_rate(self, period_days=30):
        """Calculate churn rate"""
        last_date = self.df['transaction_date'].max()
        cutoff_date = last_date - timedelta(days=period_days)
        
        # Customers active in previous period
        prev_active = self.df[self.df['transaction_date'] < cutoff_date]['customer_id'].unique()
        
        # Customers active in current period
        curr_active = self.df[self.df['transaction_date'] >= cutoff_date]['customer_id'].unique()
        
        # Churned customers
        churned = len([c for c in prev_active if c not in curr_active])
        churn_rate = (churned / len(prev_active)) * 100 if len(prev_active) > 0 else 0
        
        return churn_rate, churned, len(prev_active)
    
    def customer_lifetime_value(self):
        """Calculate Customer Lifetime Value (CLV)"""
        clv = self.df.groupby('customer_id').agg({
            'transaction_amount': 'sum',
            'transaction_id': 'count',
            'transaction_date': ['min', 'max']
        }).reset_index()
        
        clv.columns = ['customer_id', 'total_spent', 'transaction_count', 'first_purchase', 'last_purchase']
        clv['customer_age_days'] = (clv['last_purchase'] - clv['first_purchase']).dt.days
        clv['avg_transaction_value'] = clv['total_spent'] / clv['transaction_count']
        
        return clv.sort_values('total_spent', ascending=False)
    
    def repeat_purchase_analysis(self):
        """Analyze repeat purchase behavior"""
        customer_purchases = self.df.groupby('customer_id').size()
        
        repeat_stats = {
            'total_customers': len(customer_purchases),
            'one_time_buyers': len(customer_purchases[customer_purchases == 1]),
            'repeat_customers': len(customer_purchases[customer_purchases > 1]),
            'repeat_rate': (len(customer_purchases[customer_purchases > 1]) / len(customer_purchases)) * 100,
            'avg_purchases': customer_purchases.mean(),
            'max_purchases': customer_purchases.max(),
            'min_purchases': customer_purchases.min()
        }
        
        return repeat_stats, customer_purchases
    
    def customer_segmentation(self):
        """Segment customers using RFM analysis"""
        now = self.df['transaction_date'].max()
        
        rfm = self.df.groupby('customer_id').agg({
            'transaction_date': lambda x: (now - x.max()).days,  # Recency
            'transaction_id': 'count',  # Frequency
            'transaction_amount': 'sum'  # Monetary
        }).reset_index()
        
        rfm.columns = ['customer_id', 'recency', 'frequency', 'monetary']
        
        # Quartile-based scoring
        rfm['R_score'] = pd.qcut(rfm['recency'], 4, labels=[4, 3, 2, 1])
        rfm['F_score'] = pd.qcut(rfm['frequency'].rank(method='first'), 4, labels=[1, 2, 3, 4])
        rfm['M_score'] = pd.qcut(rfm['monetary'], 4, labels=[1, 2, 3, 4])
        
        rfm['RFM_score'] = rfm['R_score'].astype(str) + rfm['F_score'].astype(str) + rfm['M_score'].astype(str)
        
        # Segment classification
        def segment_customer(score):
            if score in ['444', '443', '434', '433']:
                return 'Champions'
            elif score in ['111', '112', '121', '122']:
                return 'Lost'
            elif score in ['333', '334', '343', '344']:
                return 'Loyal'
            elif score in ['211', '212', '221']:
                return 'At Risk'
            else:
                return 'Potential'
        
        rfm['segment'] = rfm['RFM_score'].apply(segment_customer)
        
        return rfm
    
    def visualizations(self, output_dir='visualizations'):
        """Generate comprehensive visualizations"""
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        # 1. Retention Rate Heatmap
        plt.figure(figsize=(14, 8))
        retention = self.calculate_retention_rate()
        sns.heatmap(retention.iloc[:, :13], annot=True, fmt='.0%', cmap='RdYlGn')
        plt.title('Customer Retention Rate by Cohort', fontsize=16, fontweight='bold')
        plt.xlabel('Months Since First Purchase')
        plt.ylabel('Cohort Month')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/retention_heatmap.png', dpi=300)
        plt.close()
        
        # 2. Churn Rate Over Time
        churn_rate, _, _ = self.calculate_churn_rate()
        
        # 3. Customer Lifetime Value Distribution
        clv = self.customer_lifetime_value()
        plt.figure(figsize=(12, 6))
        plt.hist(clv['total_spent'], bins=50, edgecolor='black', alpha=0.7)
        plt.title('Customer Lifetime Value Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Total Spent ($)')
        plt.ylabel('Number of Customers')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/clv_distribution.png', dpi=300)
        plt.close()
        
        # 4. RFM Segmentation
        rfm = self.customer_segmentation()
        segment_counts = rfm['segment'].value_counts()
        plt.figure(figsize=(10, 6))
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FFA07A', '#98D8C8']
        segment_counts.plot(kind='bar', color=colors)
        plt.title('Customer Segments Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Segment')
        plt.ylabel('Number of Customers')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f'{output_dir}/segmentation.png', dpi=300)
        plt.close()
        
        # 5. Repeat Purchase Behavior
        _, customer_purchases = self.repeat_purchase_analysis()
        purchase_dist = customer_purchases.value_counts().sort_index()
        plt.figure(figsize=(12, 6))
        purchase_dist.plot(kind='bar', color='steelblue', edgecolor='black')
        plt.title('Purchase Frequency Distribution', fontsize=14, fontweight='bold')
        plt.xlabel('Number of Purchases')
        plt.ylabel('Number of Customers')
        plt.tight_layout()
        plt.savefig(f'{output_dir}/purchase_frequency.png', dpi=300)
        plt.close()
        
        print(f"Visualizations saved to {output_dir}/")
    
    def generate_report(self):
        """Generate comprehensive analysis report"""
        print("\n" + "="*60)
        print("CUSTOMER RETENTION ANALYSIS REPORT")
        print("="*60)
        
        # Churn Analysis
        churn_rate, churned, prev_active = self.calculate_churn_rate()
        print(f"\n📊 CHURN ANALYSIS")
        print(f"  Churn Rate: {churn_rate:.2f}%")
        print(f"  Churned Customers: {churned}")
        print(f"  Previously Active: {prev_active}")
        
        # CLV Analysis
        print(f"\n💰 CUSTOMER LIFETIME VALUE")
        clv = self.customer_lifetime_value()
        print(f"  Average CLV: ${clv['total_spent'].mean():.2f}")
        print(f"  Median CLV: ${clv['total_spent'].median():.2f}")
        print(f"  Total Revenue: ${clv['total_spent'].sum():.2f}")
        
        # Repeat Purchase Analysis
        print(f"\n🔄 REPEAT PURCHASE BEHAVIOR")
        repeat_stats, _ = self.repeat_purchase_analysis()
        print(f"  Total Customers: {repeat_stats['total_customers']}")
        print(f"  One-Time Buyers: {repeat_stats['one_time_buyers']}")
        print(f"  Repeat Customers: {repeat_stats['repeat_customers']}")
        print(f"  Repeat Rate: {repeat_stats['repeat_rate']:.2f}%")
        print(f"  Average Purchases per Customer: {repeat_stats['avg_purchases']:.2f}")
        
        # RFM Segmentation
        print(f"\n👥 CUSTOMER SEGMENTATION (RFM)")
        rfm = self.customer_segmentation()
        for segment in rfm['segment'].unique():
            count = len(rfm[rfm['segment'] == segment])
            avg_value = rfm[rfm['segment'] == segment]['monetary'].mean()
            print(f"  {segment}: {count} customers (Avg Value: ${avg_value:.2f})")
        
        print("\n" + "="*60 + "\n")# Customer-Retention-Analysis
This project analyzes customer retention metrics to understand customer behavior and identify factors influencing churn. It includes visualizations for retention rates, cohort analysis, customer lifetime value (CLV), repeat purchase behavior, and customer segmentation. 
