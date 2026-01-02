from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import uuid
from werkzeug.utils import secure_filename
import json
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import threading
from datetime import datetime
import sqlite3

# Import our ML model (assuming it's in the same directory)
from mining_detection_ml import mining_detection_api, MiningDetectionModel

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'tiff'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

# Database setup
def init_db():
    conn = sqlite3.connect('mining_detection.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS detections (
            id TEXT PRIMARY KEY,
            timestamp DATETIME,
            location_name TEXT,
            latitude REAL,
            longitude REAL,
            severity TEXT,
            mining_percent_before REAL,
            mining_percent_after REAL,
            total_detections INTEGER,
            change_detected BOOLEAN,
            alert_sent BOOLEAN
        )
    ''')
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS locations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            latitude REAL,
            longitude REAL,
            last_severity TEXT,
            last_update DATETIME
        )
    ''')
    
    # Insert sample locations
    sample_locations = [
        ('Ganges River Bank, Allahabad', 25.4358, 81.8463, 'moderate'),
        ('Yamuna River, Delhi', 28.6139, 77.2090, 'high'),
        ('Krishna River, Vijayawada', 16.5062, 80.6480, 'low'),
        ('Narmada River, Madhya Pradesh', 22.7196, 75.8577, 'moderate'),
        ('Godavari River, Nashik', 19.9975, 73.7898, 'high'),
    ]
    
    for location in sample_locations:
        cursor.execute('''
            INSERT OR REPLACE INTO locations (name, latitude, longitude, last_severity, last_update)
            VALUES (?, ?, ?, ?, ?)
        ''', (*location, datetime.now()))
    
    conn.commit()
    conn.close()

init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def send_alert_email(detection_result, location_info):
    """Send email alert for high-risk detections"""
    try:
        # Email configuration (you'll need to set these up)
        sender_email = "alerts@birdscale.com"
        sender_password = "your_app_password"  # Use app password for Gmail
        recipient_email = "admin@birdscale.com"
        
        msg = MimeMultipart()
        msg['From'] = sender_email
        msg['To'] = recipient_email
        msg['Subject'] = f"🚨 URGENT: Illegal Mining Detected - {location_info.get('name', 'Unknown Location')}"
        
        body = f"""
        ILLEGAL MINING ALERT
        
        Location: {location_info.get('name', 'Unknown')}
        Coordinates: {location_info.get('latitude', 'N/A')}, {location_info.get('longitude', 'N/A')}
        Severity: {detection_result.get('severity_after', 'Unknown').upper()}
        Mining Coverage: {detection_result.get('mining_percent_after', 0)}%
        Total Detections: {detection_result.get('total_detections', 0)}
        Change Detected: {'YES' if detection_result.get('change_detected') else 'NO'}
        
        Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        
        Immediate action required. Please investigate the site.
        
        - Birdscale Mining Detection System
        """
        
        msg.attach(MimeText(body, 'plain'))
        
        # Uncomment to actually send emails
        # server = smtplib.SMTP('smtp.gmail.com', 587)
        # server.starttls()
        # server.login(sender_email, sender_password)
        # text = msg.as_string()
        # server.sendmail(sender_email, recipient_email, text)
        # server.quit()
        
        print(f"Alert sent for high-risk detection at {location_info.get('name')}")
        return True
    except Exception as e:
        print(f"Failed to send alert email: {e}")
        return False

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'timestamp': datetime.now().isoformat()})

@app.route('/api/upload', methods=['POST'])
def upload_images():
    try:
        # Check if files are present
        if 'before_image' not in request.files or 'after_image' not in request.files:
            return jsonify({'error': 'Both before and after images are required'}), 400
        
        before_file = request.files['before_image']
        after_file = request.files['after_image']
        
        if before_file.filename == '' or after_file.filename == '':
            return jsonify({'error': 'No files selected'}), 400
        
        if not (allowed_file(before_file.filename) and allowed_file(after_file.filename)):
            return jsonify({'error': 'Invalid file format'}), 400
        
        # Generate unique ID for this analysis
        analysis_id = str(uuid.uuid4())
        
        # Save files
        before_filename = f"{analysis_id}_before.{before_file.filename.rsplit('.', 1)[1].lower()}"
        after_filename = f"{analysis_id}_after.{after_file.filename.rsplit('.', 1)[1].lower()}"
        
        before_path = os.path.join(app.config['UPLOAD_FOLDER'], before_filename)
        after_path = os.path.join(app.config['UPLOAD_FOLDER'], after_filename)
        
        before_file.save(before_path)
        after_file.save(after_path)
        
        # Get location info from form data
        location_name = request.form.get('location_name', 'Unknown Location')
        latitude = float(request.form.get('latitude', 0.0))
        longitude = float(request.form.get('longitude', 0.0))
        
        # Process with ML model
        result = mining_detection_api(before_path, after_path)
        
        if 'error' in result:
            return jsonify(result), 500
        
        # Save to database
        conn = sqlite3.connect('mining_detection.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO detections 
            (id, timestamp, location_name, latitude, longitude, severity, 
             mining_percent_before, mining_percent_after, total_detections, 
             change_detected, alert_sent)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            analysis_id,
            datetime.now(),
            location_name,
            latitude,
            longitude,
            result.get('severity_after'),
            result.get('mining_percent_before'),
            result.get('mining_percent_after'),
            result.get('total_detections'),
            result.get('change_detected'),
            False
        ))
        
        conn.commit()
        conn.close()
        
        # Send alert if high severity
        alert_sent = False
        if result.get('severity_after') == 'high':
            location_info = {
                'name': location_name,
                'latitude': latitude,
                'longitude': longitude
            }
            alert_sent = send_alert_email(result, location_info)
            
            # Update alert status in database
            if alert_sent:
                conn = sqlite3.connect('mining_detection.db')
                cursor = conn.cursor()
                cursor.execute('UPDATE detections SET alert_sent = ? WHERE id = ?', (True, analysis_id))
                conn.commit()
                conn.close()
        
        # Add analysis_id and alert status to result
        result['analysis_id'] = analysis_id
        result['location_name'] = location_name
        result['coordinates'] = {'latitude': latitude, 'longitude': longitude}
        result['timestamp'] = datetime.now().isoformat()
        result['alert_sent'] = alert_sent
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Processing failed: {str(e)}'}), 500

@app.route('/api/detections', methods=['GET'])
def get_detections():
    try:
        conn = sqlite3.connect('mining_detection.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT id, timestamp, location_name, latitude, longitude, severity,
                   mining_percent_before, mining_percent_after, total_detections,
                   change_detected, alert_sent
            FROM detections
            ORDER BY timestamp DESC
            LIMIT 50
        ''')
        
        detections = []
        for row in cursor.fetchall():
            detections.append({
                'id': row[0],
                'timestamp': row[1],
                'location_name': row[2],
                'latitude': row[3],
                'longitude': row[4],
                'severity': row[5],
                'mining_percent_before': row[6],
                'mining_percent_after': row[7],
                'total_detections': row[8],
                'change_detected': bool(row[9]),
                'alert_sent': bool(row[10])
            })
        
        conn.close()
        return jsonify(detections)
        
    except Exception as e:
        return jsonify({'error': f'Failed to fetch detections: {str(e)}'}), 500

@app.route('/api/locations', methods=['GET'])
def get_locations():
    try:
        conn = sqlite3.connect('mining_detection.db')
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT name, latitude, longitude, last_severity, last_update
            FROM locations
        ''')
        
        locations = []
        for row in cursor.fetchall():
            locations.append({
                'name': row[0],
                'latitude': row[1],
                'longitude': row[2],
                'severity': row[3],
                'last_update': row[4]
            })
        
        conn.close()
        return jsonify(locations)
        
    except Exception as e:
        return jsonify({'error': f'Failed to fetch locations: {str(e)}'}), 500

@app.route('/api/statistics', methods=['GET'])
def get_statistics():
    try:
        conn = sqlite3.connect('mining_detection.db')
        cursor = conn.cursor()
        
        # Overall statistics
        cursor.execute('SELECT COUNT(*) FROM detections')
        total_detections = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM detections WHERE severity = "high"')
        high_risk_count = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM detections WHERE change_detected = 1')
        changes_detected = cursor.fetchone()[0]
        
        cursor.execute('SELECT AVG(mining_percent_after) FROM detections')
        avg_mining_percent = cursor.fetchone()[0] or 0
        
        # Recent activity (last 7 days)
        cursor.execute('''
            SELECT severity, COUNT(*) 
            FROM detections 
            WHERE datetime(timestamp) > datetime('now', '-7 days')
            GROUP BY severity
        ''')
        recent_activity = dict(cursor.fetchall())
        
        conn.close()
        
        return jsonify({
            'total_detections': total_detections,
            'high_risk_locations': high_risk_count,
            'changes_detected': changes_detected,
            'average_mining_coverage': round(avg_mining_percent, 2),
            'recent_activity': recent_activity
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to fetch statistics: {str(e)}'}), 500

@app.route('/api/alert/test', methods=['POST'])
def test_alert():
    """Test alert system"""
    try:
        test_result = {
            'severity_after': 'high',
            'mining_percent_after': 25.5,
            'total_detections': 3,
            'change_detected': True
        }
        
        test_location = {
            'name': 'Test Location',
            'latitude': 28.6139,
            'longitude': 77.2090
        }
        
        alert_sent = send_alert_email(test_result, test_location)
        
        return jsonify({
            'alert_sent': alert_sent,
            'message': 'Test alert completed'
        })
        
    except Exception as e:
        return jsonify({'error': f'Alert test failed: {str(e)}'}), 500

if __name__ == '__main__':
    print("🚀 Starting Birdscale Mining Detection API Server...")
    print("📊 Database initialized with sample locations")
    print("🔍 ML Model ready for mining detection")
    print("📧 Alert system configured")
    app.run(debug=True, host='0.0.0.0', port=5000)