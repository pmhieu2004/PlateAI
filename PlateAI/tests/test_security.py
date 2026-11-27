from backend.app.security import create_access_token, decode_access_token, hash_password, verify_password


def test_password_hash_and_verification():
    encoded = hash_password("A-strong-password")
    assert encoded != "A-strong-password"
    assert verify_password("A-strong-password", encoded)
    assert not verify_password("wrong-password", encoded)


def test_signed_token_roundtrip():
    token = create_access_token("user-1", "admin", minutes=5)
    payload = decode_access_token(token)
    assert payload["sub"] == "user-1"
    assert payload["role"] == "admin"

