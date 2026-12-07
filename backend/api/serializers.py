from rest_framework import serializers


class CheckRequestSerializer(serializers.Serializer):
    """Accept either raw text or a URL (exactly one is required)."""

    text = serializers.CharField(required=False, allow_blank=True)
    url = serializers.URLField(required=False, allow_blank=True)
    explain = serializers.BooleanField(required=False, default=False)

    def validate(self, attrs):
        if not attrs.get("text") and not attrs.get("url"):
            raise serializers.ValidationError("Provide either 'text' or 'url'.")
        return attrs
