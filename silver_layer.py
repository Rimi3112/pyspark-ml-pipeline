from pyspark.sql import SparkSession
from pyspark.sql.functions import col, trim, lower, regexp_replace
import os
os.environ["JAVA_HOME"] = r"C:\Progra~1\Java\jdk-17"
os.environ["HADOOP_HOME"] = r"C:\Users\rimik\OneDrive\Desktop\CA2Spark\hadoop"
os.environ["PATH"] += os.pathsep + os.path.join(os.environ["HADOOP_HOME"], "bin")

def create_silver_layer():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("SilverLayerCleansing") \
        .getOrCreate()

    print("Spark session initialized.")

    # 1. Define paths
    # The silver layer reads from bronze and writes to silver
    bronze_input_path = "datalake/bronze/"
    silver_output_path = "datalake/silver/"

    try:
        # 2. Read from Bronze Layer
        print(f"Reading data from Bronze Layer at {bronze_input_path}...")
        bronze_df = spark.read.parquet(bronze_input_path)
        
        # 3. Clean and Transform Data (Silver Layer logic)
        print("Cleansing data for Silver Layer...")
        silver_df = (
            bronze_df
            # Drop exact duplicate rows
            .dropDuplicates()
            
            # Remove rows where either review or sentiment is null
            .filter(col("review").isNotNull() & col("sentiment").isNotNull())
            
            # Standardize 'sentiment' column to lowercase and trim spaces
            .withColumn("sentiment", trim(lower(col("sentiment"))))
            
            # Basic text cleaning on the 'review' column:
            # 1. Remove HTML break tags <br /> that are very common in the IMDB dataset
            # 2. Trim leading/trailing whitespaces
            .withColumn("review", regexp_replace(col("review"), "<br />", " "))
            .withColumn("review", trim(col("review")))
        )
        
        # 4. Write to Silver Layer
        # Parquet format is used again for consistency and performance
        print(f"Writing cleansed data to Silver Layer at {silver_output_path}...")
        silver_df.write.mode("overwrite").parquet(silver_output_path)
        
        print("[SUCCESS] Successfully created the Silver Layer!")
        
        # Show a preview of the cleansed data
        print("Sample cleansed data in Silver Layer:")
        silver_df.show(5, truncate=80)

    except Exception as e:
        print(f"[ERROR] Error processing the silver layer: {e}")
        print("Make sure you have successfully run the bronze_layer.py script first.")

if __name__ == "__main__":
    create_silver_layer()


