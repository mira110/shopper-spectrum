import pandas as pd
import logging
import os

# FIXING COMPANY COMPLAINT: Adding logging instead of print statements
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

# Define the path to our dataset
file_path = 'data/Online Retail.csv'

# FIXING COMPANY COMPLAINT: Proper error handling
# Check if file exists and is not empty
if not os.path.exists(file_path):
    logging.error("ERROR: 'Online Retail.csv' not found in the 'data' folder! ❌")
    logging.error("Please make sure you downloaded it and named it exactly 'Online Retail.csv'")
    exit()
elif os.path.getsize(file_path) == 0:
    logging.error("ERROR: The file is empty! Please re-download it from Kaggle. ❌")
    exit()
else:
    logging.info("Dataset file found! Loading data...")

try:
    # We use encoding='unicode_escape' because this specific dataset has special characters
    df = pd.read_csv(file_path, encoding='unicode_escape')
    logging.info("CSV Dataset loaded successfully! ✅")
except Exception as e:
    logging.error(f"ERROR reading the CSV file: {e} ❌")
    exit()

# Display the first 5 rows of the dataset so we understand the structure
logging.info("Here is a preview of the raw data:")
print(df.head())
print("\n") 

# Check how many empty (null) values exist in each column
missing_values = df.isnull().sum()
logging.info("Missing values in each column:")
print(missing_values)
print("\n")

# Calculate the percentage of missing CustomerIDs
total_rows = len(df)
missing_customers = df['CustomerID'].isnull().sum()
percentage_missing = (missing_customers / total_rows) * 100
logging.info(f"Percentage of missing CustomerIDs: {percentage_missing:.2f}%")

# BEFORE CLEANING: Save the original number of rows
original_rows = len(df)

# 1. Remove rows with missing CustomerID
# WHY: We cannot segment a customer if we don't know who they are.
df.dropna(subset=['CustomerID'], inplace=True)

# 2. FIXING DATA BUG: Remove hidden spaces from product names
# WHY: The dataset has duplicates like "NINE DRAWER OFFICE TIDY " and "NINE DRAWER OFFICE TIDY". 
# Stripping spaces ensures our recommendation engine treats them as the exact same product.
df['Description'] = df['Description'].str.strip()

# 3. Exclude cancelled invoices (InvoiceNo starting with 'C')
# WHY: 'C' stands for Cancelled/Returned. We only want successful purchases.
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

# 4. Remove negative or zero quantities and prices
# WHY: You cannot buy -5 items in a real purchase scenario.
df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]

# AFTER CLEANING: Check the new number of rows
cleaned_rows = len(df)
logging.info(f"Cleaning complete. Rows went from {original_rows} to {cleaned_rows}. ✅")

# Let's verify there are no missing values left
logging.info(f"Missing CustomerIDs left: {df['CustomerID'].isnull().sum()}")

# Let's verify there are no negative quantities left
logging.info(f"Minimum Quantity is now: {df['Quantity'].min()}")

# Let's verify there are no 'C' invoices left
cancelled_invoices_left = df[df['InvoiceNo'].astype(str).str.startswith('C')].shape[0]
logging.info(f"Cancelled invoices left: {cancelled_invoices_left}")

# Save the cleaned dataframe to a new CSV file
df.to_csv('data/cleaned_data.csv', index=False)
logging.info("Cleaned data saved to 'data/cleaned_data.csv' successfully! 🎉")