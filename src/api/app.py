"""Flask application factory for MediSpark AI."""

from flask import Flask
from flask_cors import CORS

from src.api.middleware.errors import register_error_handlers
from src.api.routes.data_routes import data_bp
from src.api.routes.model_routes import model_bp
from src.api.utils.logging_config import configure_logging
from src.config.settings import ensure_directories, settings
from src.database.connection import initialize_database


def create_app() -> Flask:
    """Create and configure the Flask API application."""

    configure_logging()
    ensure_directories()
    app = Flask(__name__)
    CORS(app, resources={r"/api/*": {"origins": settings.cors_origins}})
    register_error_handlers(app)
    app.register_blueprint(data_bp)
    app.register_blueprint(model_bp)
    initialize_database()

    @app.get("/health")
    def health_check():
        """Return a lightweight liveness response."""

        return {"status": "ok", "service": settings.app_name}

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host=settings.api_host, port=settings.api_port, debug=settings.flask_env == "development")
