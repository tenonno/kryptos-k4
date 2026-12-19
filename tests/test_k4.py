"""Sanity tests for the shared k4 library."""

import unittest

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    quagmire3_decrypt,
    recover_key_stream,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps


class TestK4Library(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(len(K4_CIPHERTEXT), 97)
        self.assertEqual(K4_CIPHERTEXT[21:34], "FLRVQQPRNGKSS")
        self.assertEqual(K4_CIPHERTEXT[63:74], "NYPVTTMZFPK")
        self.assertEqual(len(CRIB_CHARS), 24)
        self.assertEqual(make_keyed_alphabet("KRYPTOS"), KRYPTOS_ALPHABET)

    def test_vigenere_roundtrip(self) -> None:
        pt = "EASTNORTHEASTBERLINCLOCK"
        for alpha in (STD_ALPHABET, KRYPTOS_ALPHABET):
            ct = vigenere_encrypt(pt, "PALIMPSEST", alphabet=alpha)
            self.assertEqual(vigenere_decrypt(ct, "PALIMPSEST", alphabet=alpha), pt)
            key_stream = recover_key_stream(ct, pt, alphabet=alpha, mode="vigenere")
            self.assertTrue("PALIMPSESTPALIMPSESTPALI".startswith(key_stream))

    def test_beaufort_and_variant(self) -> None:
        pt = "BERLINCLOCK"
        key = "ABSCISSA"
        ct_b = beaufort_decrypt(pt, key)  # Beaufort is reciprocal
        self.assertEqual(beaufort_decrypt(ct_b, key), pt)

        ct_v = vigenere_decrypt(pt, key)  # Variant Beaufort encrypt is Vigenere decrypt
        self.assertEqual(variant_beaufort_decrypt(ct_v, key), pt)

    def test_quagmire3_k1_snippet(self) -> None:
        # K1 start: EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJ -> BETWEENSUBTLESHADINGANDTHEABSENC
        k1_ct = "EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJ"
        k1_pt = "BETWEENSUBTLESHADINGANDTHEABSENC"
        self.assertEqual(
            quagmire3_decrypt(k1_ct, "PALIMPSEST", alphabet=KRYPTOS_ALPHABET),
            k1_pt,
        )

    def test_autokey_roundtrip(self) -> None:
        pt = "EASTNORTHEAST"
        primer = "KRYPTOS"
        key = (primer + pt)[: len(pt)]
        ct = vigenere_encrypt(pt, key)
        self.assertEqual(autokey_vigenere_decrypt(ct, primer), pt)

    def test_ioc_range(self) -> None:
        ioc = index_of_coincidence(K4_CIPHERTEXT)
        self.assertGreater(ioc, 0.03)
        self.assertLess(ioc, 0.05)

    def test_check_cribs(self) -> None:
        dummy = ["A"] * 97
        for i, ch in CRIB_CHARS.items():
            dummy[i] = ch
        self.assertEqual(check_cribs("".join(dummy)), (24, 24))

    def test_k1_k2_k3_decryption(self) -> None:
        self.assertEqual(
            decrypt_k1(),
            "BETWEENSUBTLESHADINGANDTHEABSENCEOFLIGHTLIESTHENUANCEOFIQLUSION",
        )
        k2 = decrypt_k2()
        self.assertTrue(k2.startswith("ITWASTOTALLYINVISIBLE"))
        self.assertTrue(k2.endswith("IDBYROWS"))
        k3 = decrypt_k3_steps()["plaintext"]
        self.assertTrue(k3.startswith("SLOWLYDESPARATLYSLOWLY"))
        self.assertTrue(k3.endswith("CANYOUSEEANYTHINGQ"))


if __name__ == "__main__":
    unittest.main()
