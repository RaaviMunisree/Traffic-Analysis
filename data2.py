import pandas as pd

# Load dataset (Update file path if needed)
file_path ="C:/Users/Sai Bhargavi/OneDrive/Desktop/TrafficAnalysis/TrafficDS .csv"
df = pd.read_csv(file_path)

# Convert 'TIME' column to datetime format (assuming it's in HH:MM format)
df['TIME'] = pd.to_datetime(df['TIME'], format='%H:%M').dt.time

# Define peak hours (8-10 AM & 4-6 PM)
morning_start = pd.to_datetime("08:00", format='%H:%M').time()
morning_end = pd.to_datetime("10:00", format='%H:%M').time()
evening_start = pd.to_datetime("16:00", format='%H:%M').time()
evening_end = pd.to_datetime("18:00", format='%H:%M').time()

# Update congestion value for Monday-Friday during peak hours
df.loc[
    (df['DAY'].str.strip().isin(['MONDAY', 'TUESDAY', 'WEDNESDAY', 'THURSDAY', 'FRIDAY'])) & 
    ((df['TIME'] >= morning_start) & (df['TIME'] <= morning_end) | 
     (df['TIME'] >= evening_start) & (df['TIME'] <= evening_end)), 
    'CONGESTION'
] = 2

# Overwrite the original dataset with updated values
df.to_csv(file_path, index=False)

print("Dataset successfully updated and overwritten! ✅")
