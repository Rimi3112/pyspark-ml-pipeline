from pyspark.sql import SparkSession
import os
os.environ["JAVA_HOME"] = r"C:\Progra~1\Java\jdk-17"
os.environ["HADOOP_HOME"] = r"C:\Users\rimik\OneDrive\Desktop\CA2Spark\hadoop"
os.environ["PATH"] += os.pathsep + os.path.join(os.environ["HADOOP_HOME"], "bin")

def create_bronze_layer():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("BronzeLayerIngestion") \
        .getOrCreate()

    print("Spark session initialized.")

    # 1. Define paths
    # Note: Update 'source_data_path' with the actual path to your raw data
    # (e.g., if it's a folder of CSVs, point to the folder or a specific file)
    source_data_path = r"c:\Users\rimik\OneDrive\Desktop\CA2_TextAnalytics\IMDB Dataset.csv" 
    bronze_output_path = "datalake/bronze/"

    # Create the output directory structure if running locally
    os.makedirs(bronze_output_path, exist_ok=True)

    # 2. Read Raw Data
    # In the Bronze layer, we ingest data exactly as it comes from the source system.
    # No data cleaning or aggressive transformations happen here.
    try:
        print(f"Reading raw data from {source_data_path}...")
        raw_df = spark.read.csv(source_data_path, header=True, inferSchema=True)
        
        # 3. Write to Bronze Layer
        # We save as Parquet, which is a highly optimized columnar storage format for Spark.
        print(f"Writing data to Bronze Layer at {bronze_output_path}...")
        raw_df.write.mode("overwrite").parquet(bronze_output_path)
        
        print("[SUCCESS] Successfully ingested data into the Bronze Layer!")
        
        # Display a quick preview of the ingested data
        print("Sample data in Bronze Layer:")
        raw_df.show(5)

    except Exception as e:
        print(f"[ERROR] Error processing the bronze layer: {e}")
        print(f"Make sure you have your raw dataset placed at: '{source_data_path}'.")

if __name__ == "__main__":
    create_bronze_layer()


