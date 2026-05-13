import java.io.*;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.Scanner;

public class CropRecommendation {
    public static void main(String[] args) {
        Scanner sc = new Scanner(System.in);

        System.out.println("=== Smart Crop Recommendation System ===");

        System.out.print("Enter Nitrogen (N): ");
        double N = sc.nextDouble();

        System.out.print("Enter Phosphorus (P): ");
        double P = sc.nextDouble();

        System.out.print("Enter Potassium (K): ");
        double K = sc.nextDouble();

        System.out.print("Enter Temperature (°C): ");
        double temperature = sc.nextDouble();

        System.out.print("Enter Humidity (%): ");
        double humidity = sc.nextDouble();

        System.out.print("Enter pH value: ");
        double ph = sc.nextDouble();

        System.out.print("Enter Rainfall (mm): ");
        double rainfall = sc.nextDouble();

        try {
            // Flask API endpoint
            URL url = new URL("http://127.0.0.1:5000/predict");
            HttpURLConnection conn = (HttpURLConnection) url.openConnection();

            conn.setRequestMethod("POST");
            conn.setRequestProperty("Content-Type", "application/json; utf-8");
            conn.setDoOutput(true);

            // JSON input
            String jsonInput = String.format(
                "{\"N\": %.2f, \"P\": %.2f, \"K\": %.2f, \"temperature\": %.2f, \"humidity\": %.2f, \"ph\": %.2f, \"rainfall\": %.2f}",
                N, P, K, temperature, humidity, ph, rainfall
            );

            try (OutputStream os = conn.getOutputStream()) {
                byte[] input = jsonInput.getBytes(StandardCharsets.UTF_8);
                os.write(input, 0, input.length);
            }

            // Read response
            StringBuilder response = new StringBuilder();
            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(conn.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    response.append(line.trim());
                }
            }

            System.out.println("\nRecommended Crop: " + response);

        } catch (Exception e) {
            System.out.println("Error connecting to Flask API: " + e.getMessage());
        }

        sc.close();
    }
}
