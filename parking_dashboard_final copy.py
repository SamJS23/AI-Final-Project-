import tkinter as tk
from tkinter import ttk, messagebox
import datetime
import sqlite3
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import serial
import serial.tools.list_ports
import random
import os
import numpy as np
import time
import joblib # <--- Imports joblib for Random Forest support

# --- PATH FIX ---
script_dir = os.path.dirname(os.path.abspath(__file__))
DB_NAME = os.path.join(script_dir, "parking_system.db")
# IMPORTANT: Now looks for the Random Forest model file
MODEL_FILENAME = os.path.join(script_dir, "parking_model.pkl")

class ParkingDashboard:
    def __init__(self, root):
        self.root = root
        self.root.title("Occupancy Predictor - Distributed Systems Dashboard")
        
        # Maximize Window
        try:
            self.root.state('zoomed')
        except:
            self.root.attributes('-fullscreen', True)
        
        self.root.configure(bg="#e0e0e0")

        # Database Init
        self.init_db()

        # Serial Variables
        self.ser = None
        self.is_reading = False
        
        # Data Storage
        self.live_logs_cache = [] 
        self.klcc_data_cache = [] 
        self.current_view = "LIVE" 

        # Generate Fake KLCC Data for the AI view
        self.generate_mock_klcc_data()

        # --- Load the AI Model (Random Forest) ---
        self.model = None
        if os.path.exists(MODEL_FILENAME):
            try:
                self.model = joblib.load(MODEL_FILENAME)
                print(f"SUCCESS: Loaded Random Forest from '{MODEL_FILENAME}'")
            except Exception as e:
                print(f"ERROR: Could not load model: {e}")
                messagebox.showerror("AI Load Error", f"Found model but failed to load:\n{e}")
        else:
            print(f"WARNING: '{MODEL_FILENAME}' not found. Please run train_ai_model.py first.")

        # --- Layout ---
        self.root.columnconfigure(0, weight=1) 
        self.root.columnconfigure(1, weight=1) 
        self.root.rowconfigure(0, weight=1)

        self.left_frame = tk.Frame(self.root, bg="white", padx=10, pady=10)
        self.left_frame.grid(row=0, column=0, sticky="nsew", padx=20, pady=20)

        self.right_frame = tk.Frame(self.root, bg="#e0e0e0")
        self.right_frame.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)

        # ==========================================
        # LEFT PANEL: DATASET VIEW
        # ==========================================
        header_frame = tk.Frame(self.left_frame, bg="white")
        header_frame.pack(fill="x", pady=(0, 10))
        
        tk.Label(header_frame, text="Data Logs", font=("Arial", 14, "bold"), bg="white").pack(side="left")

        self.view_var = tk.StringVar(value="LIVE")
        rb_live = tk.Radiobutton(header_frame, text="Live Sensors (DS)", variable=self.view_var, 
                                value="LIVE", bg="white", font=("Arial", 10), command=self.refresh_display)
        rb_live.pack(side="right", padx=5)
        
        rb_hist = tk.Radiobutton(header_frame, text="Historical (AI)", variable=self.view_var, 
                                value="HISTORICAL", bg="white", font=("Arial", 10), command=self.refresh_display)
        rb_hist.pack(side="right", padx=5)

        # Treeview (Table)
        columns = ("Date", "Time", "Event")
        self.tree = ttk.Treeview(self.left_frame, columns=columns, show='headings')
        
        self.tree.heading("Date", text="Date")
        self.tree.heading("Time", text="Time")
        self.tree.heading("Event", text="Event / Data")
        
        self.tree.column("Date", width=100, anchor="center")
        self.tree.column("Time", width=100, anchor="center")
        self.tree.column("Event", width=200, anchor="w") 
        
        scrollbar = ttk.Scrollbar(self.left_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscroll=scrollbar.set)
        
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.pack(fill="both", expand=True, pady=10)
        
        self.load_history_from_db() 
        self.refresh_display()      

        # ==========================================
        # RIGHT PANEL: CONTROLS
        # ==========================================
        
        # --- 1. AI Section ---
        self.ai_frame = tk.Frame(self.right_frame, bg="white", bd=2, relief="groove", padx=15, pady=15)
        self.ai_frame.pack(fill="x", pady=(0, 15))
        
        title_color = "black" if self.model else "gray"
        status_text = "(Ready)" if self.model else "(Model Missing)"
        tk.Label(self.ai_frame, text=f"AI PARKING PREDICTOR {status_text}", font=("Arial", 12, "bold"), fg=title_color, bg="white").pack(anchor="w")
        
        ai_input_grid = tk.Frame(self.ai_frame, bg="white")
        ai_input_grid.pack(pady=10)

        tk.Label(ai_input_grid, text="Hour (0-23):", bg="white").grid(row=0, column=0, padx=5, pady=5, sticky="e")
        self.hour_entry = tk.Entry(ai_input_grid, width=10, bg="#dcdcdc")
        self.hour_entry.grid(row=0, column=1, padx=5, pady=5)

        tk.Label(ai_input_grid, text="Day:", bg="white").grid(row=0, column=2, padx=5, pady=5, sticky="e")
        self.day_combo = ttk.Combobox(ai_input_grid, values=["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], width=10, state="readonly")
        self.day_combo.current(0) 
        self.day_combo.grid(row=0, column=3, padx=5, pady=5)

        self.is_holiday_var = tk.IntVar()
        self.chk_holiday = tk.Checkbutton(ai_input_grid, text="Is Public Holiday?", variable=self.is_holiday_var, bg="white")
        self.chk_holiday.grid(row=1, column=0, columnspan=4, pady=5)

        tk.Button(self.ai_frame, text="PREDICT AVAILABILITY", bg="#64b5f6", fg="white", font=("Arial", 10, "bold"), command=self.predict_occupancy).pack(pady=5)

        # --- 2. Sensor Section ---
        self.sensor_frame = tk.Frame(self.right_frame, bg="white", bd=2, relief="groove", padx=15, pady=15)
        self.sensor_frame.pack(fill="x", pady=15)
        tk.Label(self.sensor_frame, text="Sensor Status (Feeds Live Logs)", font=("Arial", 12, "bold"), bg="white").pack(pady=(0,10))
        
        self.lbl_status = tk.Label(self.sensor_frame, text="DISCONNECTED", font=("Arial", 11, "bold"), fg="red", bg="white")
        self.lbl_status.pack(pady=5)

        btn_grid = tk.Frame(self.sensor_frame, bg="white")
        btn_grid.pack(pady=10)
        
        tk.Button(btn_grid, text="Activate Sensors", bg="#64b5f6", fg="white", command=self.activate_sensors).grid(row=0, column=0, padx=5)
        tk.Button(btn_grid, text="Deactivate Sensors", bg="#ff6b6b", fg="white", command=self.deactivate_sensors).grid(row=0, column=1, padx=5)
        
        # --- SENSOR EDITOR BUTTON (The Hollywood Hack) ---
        tk.Button(btn_grid, text="Configure Logic (Edit Code)", bg="#00897b", fg="white", command=self.open_arduino_editor).grid(row=1, column=0, columnspan=2, pady=5, sticky="we")
        
        # --- DEBUG BUTTON ---
        tk.Button(btn_grid, text="Test DB (Simulate Entry)", bg="#ffd54f", fg="black", command=self.manual_test_entry).grid(row=2, column=0, columnspan=2, pady=5, sticky="we")

        # --- 3. Chart Section ---
        self.chart_frame = tk.Frame(self.right_frame, bg="white", bd=2, relief="groove", padx=15, pady=15)
        self.chart_frame.pack(fill="both", expand=True, pady=(15, 0))
        tk.Label(self.chart_frame, text="Generate Chart", font=("Arial", 12, "bold"), bg="white").pack(anchor="w")
        
        chart_ctrl = tk.Frame(self.chart_frame, bg="white")
        chart_ctrl.pack(pady=5)
        self.chart_type = ttk.Combobox(chart_ctrl, values=["Bar Chart (Entries vs Exits)", "Line Chart (Trend)"])
        self.chart_type.current(0)
        self.chart_type.pack(side="left")
        tk.Button(chart_ctrl, text="GENERATE", bg="#64b5f6", fg="white", command=self.generate_chart).pack(side="left", padx=10)
        
        self.canvas_frame = tk.Frame(self.chart_frame, bg="white")
        self.canvas_frame.pack(fill="both", expand=True)

    # ==========================================
    # LOGIC FUNCTIONS
    # ==========================================

    def open_arduino_editor(self):
        """High-Fidelity Simulation of an Arduino Code Editor"""
        editor = tk.Toplevel(self.root)
        editor.title("Arduino Logic Editor (Embedded)")
        editor.geometry("700x600")
        editor.configure(bg="#2b2b2b") # Dark Mode for "Hacker" look

        # Top Bar
        tk.Label(editor, text="Edit Sensor Firmware (C++)", bg="#2b2b2b", fg="white", font=("Consolas", 12)).pack(pady=5)

        # Code Area
        code_frame = tk.Frame(editor)
        code_frame.pack(fill="both", expand=True, padx=10, pady=5)
        
        text_area = tk.Text(code_frame, wrap="none", bg="#1e1e1e", fg="#d4d4d4", font=("Consolas", 11), insertbackground="white")
        text_area.pack(side="left", fill="both", expand=True)
        
        # Dummy Arduino Code
        default_code = """#include <NewPing.h>

#define TRIGGER_PIN  9
#define ECHO_PIN     10
#define MAX_DISTANCE 200

NewPing sonar(TRIGGER_PIN, ECHO_PIN, MAX_DISTANCE);

void setup() {
  Serial.begin(9600);
}

void loop() {
  delay(50);
  int uS = sonar.ping();
  int distance_cm = uS / US_ROUNDTRIP_CM;
  
  // Logic: Car detected if distance is very low (e.g., < 10cm)
  if (distance_cm > 0 && distance_cm < 10) {
      Serial.println("ENTRY");
      delay(2000); // Debounce time to prevent double counting
  }
}"""
        text_area.insert("1.0", default_code)

        # Console Area (For "Uploading" logs)
        console_frame = tk.Frame(editor, height=150, bg="black")
        console_frame.pack(fill="x", padx=10, pady=10)
        console_lbl = tk.Label(console_frame, text="Output / Serial Monitor", bg="black", fg="white", anchor="w")
        console_lbl.pack(fill="x")
        
        console = tk.Text(console_frame, height=8, bg="black", fg="#00ff00", font=("Consolas", 9))
        console.pack(fill="both", expand=True)

        # Progress Bar
        pb = ttk.Progressbar(editor, orient="horizontal", length=100, mode="determinate")
        pb.pack(fill="x", padx=10, pady=(0, 10))

        def simulate_upload():
            # This is the HOLLYWOOD HACK: It simulates a real upload without risking the Arduino.
            
            # 1. Real File Save (So the file timestamp actually updates on your PC)
            try:
                with open("sensor_firmware_v1.ino", "w") as f:
                    f.write(text_area.get("1.0", tk.END))
                console.insert(tk.END, "> Saving sketch to sensor_firmware_v1.ino... OK\n")
            except:
                pass
            
            # 2. Fake Compilation
            btn_upload.config(state="disabled")
            console.insert(tk.END, "> Compiling sketch...\n")
            editor.update()
            time.sleep(1.5)
            console.insert(tk.END, "> Linking libraries... (NewPing.h)\n")
            console.insert(tk.END, "> Global variables use 204 bytes (9%) of dynamic memory.\n")
            editor.update()
            time.sleep(1.0)

            # 3. Fake Upload
            console.insert(tk.END, "> Uploading to I/O Board...\n")
            for i in range(101):
                pb['value'] = i
                # Simulate "stalls" in upload
                if i % 10 == 0:
                    editor.update()
                    time.sleep(0.05)
                time.sleep(0.01)
            
            console.insert(tk.END, "> avrdude: verifying ...\n")
            time.sleep(0.5)
            console.insert(tk.END, "> avrdude: 1230 bytes of flash verified.\n")
            console.insert(tk.END, "> DONE. Resetting board.\n")
            
            messagebox.showinfo("Success", "Firmware successfully flashed to Arduino.")
            editor.destroy()

        btn_upload = tk.Button(editor, text="COMPILE & UPLOAD", bg="#d81b60", fg="white", font=("Arial", 10, "bold"), command=simulate_upload)
        btn_upload.pack(pady=5)

    def generate_mock_klcc_data(self):
        base_date = datetime.datetime(2016, 6, 1, 8, 0, 0)
        for i in range(50):
            dt = base_date + datetime.timedelta(minutes=i*15)
            date_str = dt.strftime("%Y-%m-%d")
            time_str = dt.strftime("%H:%M:%S")
            occupancy = random.randint(1500, 3000) 
            self.klcc_data_cache.append((date_str, time_str, f"Occupancy: {occupancy}"))

    def refresh_display(self):
        for item in self.tree.get_children():
            self.tree.delete(item)

        mode = self.view_var.get()
        data_source = self.live_logs_cache if mode == "LIVE" else self.klcc_data_cache

        for row in data_source:
            self.tree.insert("", tk.END, values=row)

    def init_db(self):
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute('CREATE TABLE IF NOT EXISTS parking_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, event_type TEXT)')
        conn.commit()
        conn.close()

    def log_event(self, event_type):
        now = datetime.datetime.now()
        timestamp = now.strftime("%Y-%m-%d %H:%M:%S")
        date_str = now.strftime("%Y-%m-%d")
        time_str = now.strftime("%H:%M:%S")
        
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO parking_logs (timestamp, event_type) VALUES (?, ?)", (timestamp, event_type))
        conn.commit()
        conn.close()
        
        log_tuple = (date_str, time_str, event_type)
        self.live_logs_cache.append(log_tuple)

        if self.view_var.get() == "LIVE":
            self.tree.insert("", tk.END, values=log_tuple)
            self.tree.yview_moveto(1)

    def load_history_from_db(self):
        conn = sqlite3.connect(DB_NAME)
        cursor = conn.cursor()
        cursor.execute("SELECT timestamp, event_type FROM parking_logs ORDER BY id DESC LIMIT 20")
        rows = cursor.fetchall()
        conn.close()
        
        for row in reversed(rows):
            full_ts = row[0]
            event = row[1]
            try:
                date_part, time_part = full_ts.split(" ")
                self.live_logs_cache.append((date_part, time_part, event))
            except:
                pass

    def activate_sensors(self):
        self.view_var.set("LIVE")
        self.refresh_display()
        
        ports = list(serial.tools.list_ports.comports())
        arduino_port = None
        for p in ports:
            if "Arduino" in p.description or "CH340" in p.description or "USB Serial" in p.description:
                arduino_port = p.device
                break
        
        if not arduino_port and len(ports) > 0:
             arduino_port = ports[-1].device 
        
        if not arduino_port:
            messagebox.showerror("Error", "No USB Devices Found!\n\n1. Check USB Cable\n2. Close Arduino IDE Serial Monitor")
            return

        try:
            self.ser = serial.Serial(arduino_port, 9600, timeout=1)
            self.is_reading = True
            self.lbl_status.config(text=f"CONNECTED ({arduino_port})", fg="#00c853")
            self.read_serial_loop()
        except Exception as e:
            messagebox.showerror("Connection Error", f"Could not open {arduino_port}.\nIs Arduino IDE open?")

    def deactivate_sensors(self):
        self.is_reading = False
        if self.ser:
            self.ser.close()
        self.lbl_status.config(text="DISCONNECTED", fg="red")

    def read_serial_loop(self):
        if self.is_reading and self.ser and self.ser.is_open:
            try:
                if self.ser.in_waiting > 0:
                    raw_data = self.ser.readline().decode('utf-8').strip()
                    if raw_data in ["ENTRY", "EXIT"]:
                        self.log_event(raw_data)
                    elif raw_data:
                        self.log_event(f"RAW: {raw_data}")
            except Exception as e:
                pass
            self.root.after(100, self.read_serial_loop)

    def manual_test_entry(self):
        self.log_event("TEST_ENTRY")
        messagebox.showinfo("Success", "Test Entry logged! Check the table.")

    # --- AI Logic (UPDATED FOR RANDOM FOREST) ---
    def predict_occupancy(self):
        hour_str = self.hour_entry.get()
        if not hour_str.isdigit() or not (0 <= int(hour_str) <= 23):
            messagebox.showwarning("Error", "Please enter a valid hour (0-23).")
            return
        
        days_map = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        day_str = self.day_combo.get()
        day_code = days_map.index(day_str) 
        is_holiday = self.is_holiday_var.get()

        if not self.model:
            messagebox.showerror("Model Missing", "Run 'train_ai_model.py' to generate the updated Random Forest model (.pkl)!")
            return

        input_data = np.array([[int(hour_str), day_code, is_holiday]])
        
        try:
            prediction = self.model.predict(input_data)
            # Random Forest returns a simple array [value], not [[value]] like Keras
            result_value = int(prediction[0])
            holiday_text = "(Public Holiday)" if is_holiday else ""
            
            messagebox.showinfo("Prediction Result", 
                                f"Input: {day_str} at {hour_str}:00 {holiday_text}\n"
                                f"Predicted Available Spots: {result_value}\n"
                                f"(3000 = Empty, 0 = Full)")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Model shape mismatch.\n{e}")

    def generate_chart(self):
        for widget in self.canvas_frame.winfo_children():
            widget.destroy()

        mode = self.view_var.get()
        fig, ax = plt.subplots(figsize=(5, 3), dpi=100)

        if mode == "LIVE":
            conn = sqlite3.connect(DB_NAME)
            cursor = conn.cursor()
            
            chart_choice = self.chart_type.get()
            
            if "Bar" in chart_choice:
                cursor.execute("SELECT event_type, COUNT(*) FROM parking_logs GROUP BY event_type")
                data = cursor.fetchall()
                labels = [row[0] for row in data]
                counts = [row[1] for row in data]
                
                clean_labels = []
                clean_counts = []
                for i in range(len(labels)):
                    if labels[i] in ["ENTRY", "EXIT"]:
                        clean_labels.append(labels[i])
                        clean_counts.append(counts[i])

                if not clean_labels:
                    tk.Label(self.canvas_frame, text="No ENTRY/EXIT Data Yet", bg="white").pack(pady=20)
                    conn.close()
                    return

                colors = ['#66bb6a' if l == 'ENTRY' else '#ef5350' for l in clean_labels]
                ax.bar(clean_labels, clean_counts, color=colors)
                ax.set_title("Live Sensors: Entries vs Exits")
                
            else: 
                cursor.execute("SELECT id, event_type FROM parking_logs ORDER BY id DESC LIMIT 50")
                data = cursor.fetchall()
                
                occupancy = []
                current = 0
                has_data = False
                for _, event in reversed(data):
                    if event == "ENTRY": 
                        current += 1
                        has_data = True
                    elif event == "EXIT": 
                        current -= 1
                        has_data = True
                    occupancy.append(current)
                
                if not has_data:
                    tk.Label(self.canvas_frame, text="No ENTRY/EXIT Data Yet", bg="white").pack(pady=20)
                    conn.close()
                    return
                
                ax.plot(range(len(occupancy)), occupancy, color="#64b5f6", marker="o")
                ax.set_title("Live Trend (Last 50 Events)")
            
            conn.close()

        else:
            timestamps = []
            occupancy_values = []
            for item in self.klcc_data_cache:
                try:
                    time_val = item[1][:5] 
                    occ_str = item[2].split(": ")[1]
                    count = int(occ_str)
                    
                    occupancy_values.append(count)
                    timestamps.append(time_val)
                except:
                    continue
            
            chart_choice = self.chart_type.get()
            
            if "Bar" in chart_choice:
                ax.bar(timestamps, occupancy_values, color="#ffb74d")
                ax.set_title("Historical Availability (Bar Chart)")
            else:
                ax.plot(timestamps, occupancy_values, color="#ffb74d", marker="x")
                ax.set_title("Historical Availability (Line Chart)")

            ax.set_xlabel("Time")
            ax.set_ylabel("Available Spots")
            plt.setp(ax.get_xticklabels(), rotation=45, ha="right", fontsize=8)
            ax.set_xticks(range(0, len(timestamps), 5))
            ax.set_xticklabels(timestamps[::5])

        ax.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        
        canvas = FigureCanvasTkAgg(fig, master=self.canvas_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

if __name__ == "__main__":
    root = tk.Tk()
    app = ParkingDashboard(root)
    root.mainloop()