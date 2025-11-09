from flask import Flask, render_template, request
import matplotlib.pyplot as plt
import cv2
import os

app = Flask(__name__)

# -------- Prediction logic --------
def predict_damage(speed, vibration, temperature, pressure):
    risk = (speed / 3000) * 0.4 + (vibration / 10) * 0.3 + (temperature / 120) * 0.2 + (pressure / 20) * 0.1
    risk = min(1.0, risk)
    if risk >= 0.8:
        result = "⚠️ High Risk: Turbine may get damaged soon!"
    elif risk >= 0.5:
        result = "⚙️ Moderate Risk: Monitor turbine closely."
    else:
        result = "✅ Safe: Turbine operating normally."
    return result, risk


# -------- Graph plotting --------
def plot_graph(speed, vibration, temperature, pressure, risk):
    plt.figure(figsize=(7, 5))
    params = ["Speed", "Vibration", "Temperature", "Pressure"]
    values = [speed / 3000, vibration / 10, temperature / 120, pressure / 20]
    plt.bar(params, values, color="#a9d6ff")
    plt.plot(params, values, color="#ff4d4d", marker="o", linewidth=2)
    plt.axhline(risk, color="green", linestyle="--", label=f"Overall Risk = {risk:.2f}")
    plt.ylim(0, 1.2)
    plt.ylabel("Normalized Value (0–1)")
    plt.title("Turbine Parameter Levels & Risk Trend")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    os.makedirs("static", exist_ok=True)
    plt.tight_layout()
    plt.savefig("static/plot.png")
    plt.close()


# -------- Flask routes --------
@app.route("/", methods=["GET", "POST"])
def index():
    result, plot_path = None, None

    if request.method == "POST" and request.form.get("mode") == "manual":
        try:
            speed = float(request.form["speed"])
            vibration = float(request.form["vibration"])
            temperature = float(request.form["temperature"])
            pressure = float(request.form["pressure"])

            result, risk = predict_damage(speed, vibration, temperature, pressure)
            plot_graph(speed, vibration, temperature, pressure, risk)
            plot_path = "static/plot.png"
        except ValueError:
            result = "❌ Invalid input. Please enter valid numeric values."

    return render_template("index.html", result=result, plot_path=plot_path)


# -------- OpenCV video analysis route --------
@app.route("/video_analysis", methods=["POST"])
def video_analysis():
    result = None
    plot_path = None

    video = request.files["video"]
    if video:
        os.makedirs("uploads", exist_ok=True)
        video_path = os.path.join("uploads", video.filename)
        video.save(video_path)

        # --- Basic OpenCV Analysis ---
        cap = cv2.VideoCapture(video_path)
        frame_count = 0
        motion_detected = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (21, 21), 0)

            if frame_count == 0:
                prev = blur
                frame_count += 1
                continue

            diff = cv2.absdiff(prev, blur)
            thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)[1]
            motion = cv2.countNonZero(thresh)
            if motion > 10000:  # threshold for excessive movement
                motion_detected += 1
            prev = blur

        cap.release()

        if motion_detected > 10:
            result = "⚠️ Turbine rotating abnormally fast — possible damage risk!"
        else:
            result = "✅ Turbine rotation appears stable."

    return render_template("index.html", result=result, plot_path=plot_path)


if __name__ == "__main__":
    app.run(debug=True)
