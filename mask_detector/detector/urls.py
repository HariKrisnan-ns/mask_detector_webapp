from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('upload/', views.upload_image, name='upload_image'),
    path('camera/', views.camera_page, name='camera_page'),
    path('predict/', views.predict_image, name='predict_image'),  # POST endpoint for predictions
]
