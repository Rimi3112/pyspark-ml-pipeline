from pyspark.sql import SparkSession
from pyspark.ml import Pipeline
import os
os.environ["JAVA_HOME"] = r"C:\Progra~1\Java\jdk-17"
os.environ["HADOOP_HOME"] = r"C:\Users\rimik\OneDrive\Desktop\CA2Spark\hadoop"
os.environ["PATH"] += os.pathsep + os.path.join(os.environ["HADOOP_HOME"], "bin")
from pyspark.ml.feature import Tokenizer, StopWordsRemover, HashingTF, IDF
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator

def run_ml_pipeline():
    # Initialize Spark Session
    spark = SparkSession.builder \
        .appName("IMDBSentimentMLPipeline") \
        .getOrCreate()

    print("Spark session initialized.")

    # 1. Define paths
    gold_input_path = "datalake/gold/"
    model_output_path = "datalake/models/sentiment_model"

    try:
        # 2. Read from Gold Layer
        print(f"Reading ML-ready data from Gold Layer at {gold_input_path}...")
        ml_data = spark.read.parquet(gold_input_path)
        
        # 3. Train/Test Split
        print("Splitting data into 80% training and 20% testing...")
        train_data, test_data = ml_data.randomSplit([0.8, 0.2], seed=42)

        # 4. Define the Pipeline Stages (NLP + Machine Learning)
        print("Configuring the Machine Learning Pipeline...")
        
        # Stage 1: Tokenize the text (split sentences into arrays of words)
        tokenizer = Tokenizer(inputCol="review", outputCol="words")
        
        # Stage 2: Remove common stop words (like "the", "and", "is", etc.)
        remover = StopWordsRemover(inputCol="words", outputCol="filtered_words")
        
        # Stage 3: Term Frequency (convert words to numeric feature vectors)
        # We use HashingTF which is highly efficient for large datasets
        hashing_tf = HashingTF(inputCol="filtered_words", outputCol="raw_features", numFeatures=10000)
        
        # Stage 4: Inverse Document Frequency (down-weights words that appear in many reviews)
        idf = IDF(inputCol="raw_features", outputCol="features")
        
        # Stage 5: The Classifier (Logistic Regression)
        lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=10)
        
        # Build the Pipeline chaining all stages together
        pipeline = Pipeline(stages=[tokenizer, remover, hashing_tf, idf, lr])
        
        # 5. Train the Model
        print("Training the Logistic Regression model... (This may take a few minutes)")
        model = pipeline.fit(train_data)
        
        # 6. Make Predictions on Test Data
        print("Making predictions on the test dataset...")
        predictions = model.transform(test_data)
        
        # 7. Evaluate the Model
        print("Evaluating model performance...")
        evaluator = BinaryClassificationEvaluator(
            labelCol="label", 
            rawPredictionCol="rawPrediction",
            metricName="areaUnderROC"
        )
        
        auc = evaluator.evaluate(predictions)
        print(f"[SUCCESS] Model Training Complete!")
        print(f"📊 Model Area Under ROC (Accuracy Metric): {auc:.4f}")
        
        # 8. Save the Model
        print(f"\nSaving the trained pipeline model to {model_output_path}...")
        model.write().overwrite().save(model_output_path)
        print("[SUCCESS] Model successfully saved and ready for deployment!")
        
        # Show a few sample predictions
        print("\nSample Predictions:")
        predictions.select("review", "label", "prediction", "probability").show(5, truncate=50)

    except Exception as e:
        print(f"[ERROR] Error during ML Pipeline execution: {e}")
        print("Make sure you have successfully run the gold_layer.py script first.")

if __name__ == "__main__":
    run_ml_pipeline()


