import uvicorn
from config.settings import settings

if __name__ == "__main__":
    uvicorn.run(
        "api_gateway.main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=True,
        timeout_keep_alive=settings.API_TIMEOUT
    )