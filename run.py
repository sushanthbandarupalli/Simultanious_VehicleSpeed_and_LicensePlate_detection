import webbrowser
import threading
import uvicorn

url = "http://localhost:8000/static/index.html"

if __name__ == "__main__":
    # Start the server first, then open the browser.
    # This avoids edge-cases where the browser auto-refresh keeps the reloader alive on Ctrl+C.
    config = uvicorn.Config(
        "app:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        access_log=False,
        log_level="warning",
    )

    server = uvicorn.Server(config)

    # Open the UI shortly after the server starts
    threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    try:
        server.run()
    except KeyboardInterrupt:
        # Ensure graceful exit on Windows terminals
        pass