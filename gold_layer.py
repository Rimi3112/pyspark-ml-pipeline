from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
import os
os.environ["JAVA_HOME"] = r"C:\Progra~1\Java\jdk-17"
os.environ["HADOOP_HOME"] = r"C:\Users\rimik\OneDrive\Desktop\CA2Spark\hadoop"
os.environ["PATH"] += os.pathsep + os.path.join(os.environ["HADOOP_HOME"], "bin")

def create_gold_layer():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("GoldLayerFeatureEngineering") \
        .getOrCreate()

    print("Spark session initialized.")

    # 1. Define paths
    # The gold layer reads the cleansed data from silver and writes out ML-ready features
    silver_input_path = "datalake/silver/"
    gold_output_path = "datalake/gold/"

    try:
        # 2. Read from Silver Layer
        print(f"Reading data from Silver Layer at {silver_input_path}...")
        silver_df = spark.read.parquet(silver_input_path)
        
        # 3. Feature Engineering for Gold Layer
        print("Performing feature engineering for Gold Layer...")
        
        # In Machine Learning, target variables need to be numeric.
        # We will map "positive" to 1 and "negative" to 0.
        # Note: Advanced NLP text transformations (like Tokenization and TF-IDF) 
        # are usually handled directly inside the PySpark ML Pipeline rather than here, 
        # so we leave the 'review' text intact for the Pipeline to consume.
        
        gold_df = (
            silver_df
            .withColumn("label", when(col("sentiment") == "positive", 1).otherwise(0))
            # Select only the columns needed for Machine Learning
            .select("review", "label")
        )
        
        # 4. Write to Gold Layer
        print(f"Writing ML-ready data to Gold Layer at {gold_output_path}...")
        gold_df.write.mode("overwrite").parquet(gold_output_path)
        
        print("[SUCCESS] Successfully created the Gold Layer!")
        
        # Show a preview of the ML-ready data
        print("Sample ML-ready data in Gold Layer:")
        gold_df.show(5, truncate=80)

    except Exception as e:
        print(f"[ERROR] Error processing the gold layer: {e}")
        print("Make sure you have successfully run the silver_layer.py script first.")

if __name__ == "__main__":
    create_gold_layer()


