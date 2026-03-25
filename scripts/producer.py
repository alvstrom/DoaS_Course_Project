import pandas as pd
import json
import time
from kafka import KafkaProducer

#kafka producer
producer = KafkaProducer(
    bootstrap_servers=['localhost:9092'],
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

topic_name = "flight_data"
file_path = "data/flight_data.csv"

def stream_shuffled_data(path, row_limit=100000):
    try:
        print(f"Loading {path} into memory")
        # Read the entire CSV
        df = pd.read_csv(path)
        
        #grabs 10k random rows from anywhere in the file
        print(f"Shuffling and selecting {row_limit} random records...")
        df_sample = df.sample(n=min(row_limit, len(df))).reset_index(drop=True)
        
        print(f"Starting to stream to Kafka topic: '{topic_name}'")
        
        count = 0
        for index, row in df_sample.iterrows():
            # Convert row to a dictionary
            # We convert everything to strings here because Spark schema expects strings 
            # before it casts them to Integers.
            flight_record = {k: str(v) for k, v in row.to_dict().items()}
            
            # Send to Kafka
            producer.send(topic_name, value=flight_record)
            count += 1
            
            #Print progress every 500 rows for keeping terminal clean
            if count % 500 == 0:
                print(f"Sent {count}/{row_limit}records")
            
            #Stream with a very sligth delay
            time.sleep(0.001)

        producer.flush()
        print(f"\Sent {count} randomized records to Kafka.")

    except FileNotFoundError:
        print(f"Error: Could not find '{path}'")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        producer.close()
        print("Kafka producer closed.")

if __name__ == "__main__":
    # I limited data to 100k random rows to avoid overwhelming system with limited resources
    stream_shuffled_data(file_path, row_limit=100000)