from django.shortcuts import render
from rest_framework.decorators import api_view
from rest_framework.response import Response
from .services import generate_rag_response

@api_view(['POST'])
def chat_api(request):
    user_message = request.data.get("message", "").strip()
    
    if not user_message:
        return Response({"error": "Message cannot be empty"}, status=400)
    
    answer, sources = generate_rag_response(user_message)
    
    return Response({
        "response": answer,
        "sources": sources
    })
# Create your views here.
