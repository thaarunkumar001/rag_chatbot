from rest_framework.decorators import api_view
from rest_framework.response import Response

from .services import generate_rag_response

MAX_MESSAGE_LENGTH = 2000


@api_view(['POST'])
def chat_api(request):
    raw_message = request.data.get("message", "")
    if not isinstance(raw_message, str):
        return Response({"error": "Message must be a string"}, status=400)

    user_message = raw_message.strip()
    if not user_message:
        return Response({"error": "Message cannot be empty"}, status=400)

    if len(user_message) > MAX_MESSAGE_LENGTH:
        return Response(
            {"error": f"Message cannot exceed {MAX_MESSAGE_LENGTH} characters"},
            status=400,
        )

    answer, sources = generate_rag_response(user_message)

    return Response({
        "response": answer,
        "sources": sources,
    })
