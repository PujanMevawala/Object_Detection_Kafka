

import streamlit as st
import cv2
from kafka import KafkaConsumer
import numpy as np
import time
import os

st.set_page_config(page_title="BigDatapedia Kafka Video Streaming", layout="wide")

# Sidebar: Controls and Info
with st.sidebar:
    st.header("Big Data Pipeline Controls")
    frame_rate = st.slider("Frame Rate (fps)", min_value=1, max_value=30, value=10)
    max_frames = st.number_input("Max Frames to Display", min_value=10, max_value=1000, value=200)
    st.markdown("---")
    st.subheader("Instructions")
    st.markdown("""
    1. Start Kafka and Zookeeper containers.
    2. Run the producer to stream video frames.
    3. Adjust frame rate and max frames as needed.
    4. View analytics and logs below.
    """)
    stats_placeholder = st.empty()
    st.markdown("---")
    st.subheader("Object Detection Analytics")
    detected_objects_placeholder = st.empty()

# Main UI
st.title("Object Detection using Kafka Video Streaming")
status_placeholder = st.empty()
frame_placeholder = st.empty()

topic = "kafka-video-topic"
kafka_server = "localhost:9092"

# YOLO model paths
yolo_cfg = "data/yolov3-320.cfg"
yolo_weights = "data/yolov3-320.weights"
yolo_names = "data/coco.names"

# Load YOLO model
def load_yolo():
    if not os.path.exists(yolo_weights):
        st.error(f"YOLO weights not found at {yolo_weights}. See data/yolov3-320.weights.txt for download instructions.")
        return None, None, None
    net = cv2.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
    with open(yolo_names, "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
    return net, classes, output_layers

net, classes, output_layers = load_yolo()

def get_consumer():
    try:
        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=[kafka_server],
            consumer_timeout_ms=10000
        )
        status_placeholder.success(f"Connected to Kafka at {kafka_server}")
        return consumer
    except Exception as e:
        status_placeholder.error(f"Kafka connection error: {e}")
        return None

def detect_objects(frame, net, output_layers, classes, conf_threshold=0.5, nms_threshold=0.4):
    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(frame, 1/255.0, (320, 320), swapRB=True, crop=False)
    net.setInput(blob)
    outs = net.forward(output_layers)
    class_ids = []
    confidences = []
    boxes = []
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > conf_threshold:
                center_x = int(detection[0] * width)
                center_y = int(detection[1] * height)
                w = int(detection[2] * width)
                h = int(detection[3] * height)
                x = int(center_x - w / 2)
                y = int(center_y - h / 2)
                boxes.append([x, y, w, h])
                confidences.append(float(confidence))
                class_ids.append(class_id)
    indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, nms_threshold)
    result = []
    for i in indices.flatten():
        box = boxes[i]
        x, y, w, h = box
        label = classes[class_ids[i]]
        conf = confidences[i]
        result.append({"box": (x, y, w, h), "label": label, "confidence": conf})
    return result

consumer = get_consumer()

frame_count = 0
start_time = time.time()
error_count = 0
object_stats = {}

if consumer and net is not None:
    st.info("Streaming video frames from Kafka. Adjust controls in the sidebar.")
    for msg in consumer:
        try:
            img_bytes = np.frombuffer(msg.value, dtype=np.uint8)
            frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
            if frame is not None:
                detections = detect_objects(frame, net, output_layers, classes)
                # Draw bounding boxes
                for det in detections:
                    x, y, w, h = det["box"]
                    label = det["label"]
                    conf = det["confidence"]
                    color = (0, 255, 0)
                    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                    cv2.putText(frame, f"{label} {conf:.2f}", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    object_stats[label] = object_stats.get(label, 0) + 1
                frame_placeholder.image(frame, channels="BGR", use_container_width=True, caption=f"Frame {frame_count+1}")
                detected_objects_placeholder.info(f"Detected objects: {', '.join([f'{k}: {v}' for k, v in object_stats.items()])}")
                frame_count += 1
            else:
                error_count += 1
                st.warning("Received an invalid frame from Kafka.")
            stats_placeholder.info(f"Frames: {frame_count} | Errors: {error_count} | Uptime: {int(time.time()-start_time)}s | FPS: {frame_rate}")
            time.sleep(1.0 / frame_rate)
            if frame_count >= max_frames:
                st.success("Max frames displayed. Restart the app to continue.")
                break
        except Exception as e:
            error_count += 1
            st.error(f"Frame processing error: {e}")
elif net is None:
    st.error("YOLO model not loaded. Please download weights and restart.")
else:
    st.error("Kafka consumer not available. Check connection and restart.")
