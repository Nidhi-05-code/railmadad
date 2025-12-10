import { useState } from "react";

export default function App() {
  const [complaint, setComplaint] = useState("");
  const [response, setResponse] = useState("");

  const handleSubmit = async () => {
    if (!complaint.trim()) {
      setResponse("Please enter a complaint.");
      return;
    }

    try {
      const res = await fetch("http://localhost:8000/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: complaint }),
      });

      const data = await res.json();
      setResponse(data.answer);
    } catch (error) {
      console.error(error);
      setResponse("Server error. Is backend running?");
    }
  };

  return (
    <div style={{ padding: "40px", maxWidth: "600px", margin: "auto" }}>
      <h1>RailMadad AI Assistant</h1>

      <textarea
        rows={4}
        style={{ width: "100%", padding: "10px", marginTop: "20px" }}
        placeholder="Enter your railway complaint..."
        value={complaint}
        onChange={(e) => setComplaint(e.target.value)}
      />

      <button
        onClick={handleSubmit}
        style={{
          marginTop: "20px",
          padding: "10px 20px",
          background: "#1976d2",
          color: "white",
          border: "none",
          cursor: "pointer",
        }}
      >
        Submit Complaint
      </button>

      <h3 style={{ marginTop: "30px" }}>Response:</h3>
      <p>{response}</p>
    </div>
  );
}