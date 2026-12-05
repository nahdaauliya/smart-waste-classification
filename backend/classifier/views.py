
from django.shortcuts import render
from django.core.files.storage import default_storage

from PIL import Image, UnidentifiedImageError

from .prediction import predict_waste
from .waste_knowledge import get_waste_information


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
                # 1. Validate image
                image = Image.open(uploaded_image)
                image.verify()

                # 2. Read image bytes for ML prediction
                uploaded_image.seek(0)
                image_bytes = uploaded_image.read()

                # Reset file pointer before saving
                uploaded_image.seek(0)

                # 3. Save uploaded image
                saved_path = default_storage.save(
                    f'waste_images/{uploaded_image.name}',
                    uploaded_image
                )

                context['image_url'] = default_storage.url(saved_path)

                # 4. Predict using SVM
                ml_result = predict_waste(image_bytes)

                predicted_label = ml_result['label'].title()

                # 5. Get information from knowledge base
                waste_info = get_waste_information(predicted_label)

                if waste_info is None:
                    context['error'] = (
                        'Waste information for this prediction '
                        'is not available.'
                    )
                else:
                    # 6. Prepare classification result
                    context['prediction'] = {
                        'label': predicted_label,
                        **waste_info
                    }

                    context['success'] = (
                        'Image successfully classified!'
                    )

            except (UnidentifiedImageError, OSError):
                context['error'] = (
                    'The uploaded file is not a valid image.'
                )

            except (ValueError, FileNotFoundError) as error:
                print(f'Classification error: {error}')
                context['error'] = (
                    'Unable to classify this image. Please try again.'
                )

    return render(request, 'classify.html', context)
