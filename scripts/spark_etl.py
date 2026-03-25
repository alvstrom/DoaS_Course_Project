from pyspark.sql import SparkSession
from pyspark.sql.functions import from_json, col, expr
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

#Spark session setup
spark = SparkSession.builder \
    .appName("FlightDelayETL") \
    .config("spark.cassandra.connection.host", "localhost") \
    .config("spark.cassandra.connection.port", "9042") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# matching the json coming from Kafka to a Spark schema
schema = StructType([
    StructField("Date", StringType(), True),
    StructField("Airline", StringType(), True),
    StructField("FlightNum", StringType(), True),
    StructField("Origin", StringType(), True),
    StructField("Dest", StringType(), True),
    StructField("DepDelay", StringType(), True),
    StructField("ArrDelay", StringType(), True),
    StructField("Distance", StringType(), True)
])


print("Reading stream from kafka topic")
#Reading stream from Kafka
raw_stream = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "localhost:9092") \
    .option("subscribe", "flight_data") \
    .option("startingOffsets", "latest") \
    .load()

# Transforming data to match Cassandra schema and types
parsed_stream = raw_stream.selectExpr("CAST(value AS STRING)") \
    .select(from_json(col("value"), schema).alias("data")) \
    .select("data.*")


clean_stream = parsed_stream \
    .withColumn("id", expr("uuid()")) \
    .withColumn("flight_date", col("Date")) \
    .withColumn("flightnum", col("FlightNum")) \
    .withColumn("airline", col("Airline")) \
    .withColumn("origin", col("Origin")) \
    .withColumn("dest", col("Dest")) \
    .withColumn("depdelay", col("DepDelay").cast(IntegerType())) \
    .withColumn("arrdelay", col("ArrDelay").cast(IntegerType())) \
    .withColumn("distance", col("Distance").cast(IntegerType())) \
    .select("id", "flight_date", "airline", "flightnum", "origin", "dest", "depdelay", "arrdelay", "distance")

print("Stream connected, writing to cassandra")

try:
    #stream into Cassandra
    query = clean_stream.writeStream \
        .format("org.apache.spark.sql.cassandra") \
        .option("checkpointLocation", "/tmp/spark_checkpoint") \
        .option("keyspace", "flight_db") \
        .option("table", "flights") \
        .outputMode("append") \
        .start()

    print("success, stream running")
    
    
    query.awaitTermination()

#eror handling
except Exception as e:
    print(f"error, stream failed: {e}")