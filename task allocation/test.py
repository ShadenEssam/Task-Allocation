import pandas as pd

df = pd.read_csv('./data/task_categories_cleaned.csv')
print("All categories in skill map:")
print(df['Category'].unique())

tasks_df = pd.read_csv('./data/tasks.csv')
print("\nAll categories in tasks:")
print(tasks_df['category'].unique())