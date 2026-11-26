
from django.shortcuts import render
from django.core.files.storage import default_storage
from PIL import Image, UnidentifiedImageError


def home(request):
    return render(request, 'home.html')


def classify(request):
    context = {}

    if request.method == 'POST':
        uploaded_image = request.FILES.get('image')

        if not uploaded_image:
            context['error'] = 'Please upload an image first.'

        elif uploaded_image.size > 5 * 1024 * 1024:
            context['error'] = 'Image size must not exceed 5 MB.'

        else:
            try:
                image = Image.open(uploaded_image)
                image.verify()

                uploaded_image.seek(0)

                saved_path = default_storage.save(
                    f'waste_images/{uploaded_image.name}',
                    uploaded_image
                )

                context['success'] = 'Image uploaded successfully!'
                context['image_url'] = default_storage.url(saved_path)

            except (UnidentifiedImageError, OSError):
                context['error'] = 'The uploaded file is not a valid image.'

    return render(request, 'classify.html', context)
