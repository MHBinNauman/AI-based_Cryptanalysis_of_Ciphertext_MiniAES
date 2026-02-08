"""
MiniAES Implementation
A simplified AES cipher for educational purposes.
"""

import base64


class MiniAES:
    """
    MiniAES encryption/decryption implementation.

    A simplified 16-bit block cipher based on AES structure,
    designed for educational purposes.

    Attributes:
        key (int): 16-bit encryption key (0-65535)
    """

    def __init__(self, key):
        """
        Initialize MiniAES with a key.

        Args:
            key (int): Encryption key (integer 0-65535)
        """
        self.key = key & 0xFFFF  # Ensure 16-bit key

        self.__s_box = {
            0: '1110', 1: '0100', 2: '1101', 3: '0001',
            4: '0010', 5: '1111', 6: '1011', 7: '1000',
            8: '0011', 9: '1010', 10: '0110', 11: '1100',
            12: '0101', 13: '1001', 14: '0000', 15: '0111'
        }

        self.__inv_s_box = {
            0: '1110', 1: '0011', 2: '0100', 3: '1000',
            4: '0001', 5: '1100', 6: '1010', 7: '1111',
            8: '0111', 9: '1101', 10: '1001', 11: '0110',
            12: '1011', 13: '0010', 14: '0000', 15: '0101'
        }

        # Generate round keys
        self._generate_round_keys()

    def _generate_round_keys(self):
        """Generate K0, K1, and K2 from the master key."""
        self.K0 = format(self.key, '016b')
        k0_nibbles = [self.K0[i:i+4] for i in range(0, 16, 4)]

        # Generate K1
        k1_n0 = format(int(k0_nibbles[0], 2) ^ int(self.__subNibbles(int(k0_nibbles[3], 2)), 2) ^ 1, '04b')
        k1_n1 = format(int(k0_nibbles[1], 2) ^ int(k1_n0, 2), '04b')
        k1_n2 = format(int(k0_nibbles[2], 2) ^ int(k1_n1, 2), '04b')
        k1_n3 = format(int(k0_nibbles[3], 2) ^ int(k1_n2, 2), '04b')
        self.K1 = k1_n0 + k1_n1 + k1_n2 + k1_n3

        k1_nibbles = [self.K1[i:i+4] for i in range(0, 16, 4)]

        # Generate K2
        k2_n0 = format(int(k1_nibbles[0], 2) ^ int(self.__subNibbles(int(k1_nibbles[3], 2)), 2) ^ 2, '04b')
        k2_n1 = format(int(k1_nibbles[1], 2) ^ int(k2_n0, 2), '04b')
        k2_n2 = format(int(k1_nibbles[2], 2) ^ int(k2_n1, 2), '04b')
        k2_n3 = format(int(k1_nibbles[3], 2) ^ int(k2_n2, 2), '04b')
        self.K2 = k2_n0 + k2_n1 + k2_n2 + k2_n3

    def _encrypt_block(self, block_binary):
        """Encrypt a single 16-bit block."""
        ciphertext = self.__keyAddition(block_binary, self.K0)
        ciphertext = self.__Round1(ciphertext)
        ciphertext = self.__Round2(ciphertext)
        return ciphertext

    def _decrypt_block(self, block_binary):
        """Decrypt a single 16-bit block."""
        decrypted = self.__keyAddition(block_binary, self.K2)
        decrypted = self.__Round1_inv(decrypted)
        decrypted = self.__Round2_inv(decrypted)
        return decrypted

    def encrypt_string(self, plaintext):
        """
        Encrypt a string using MiniAES.

        Args:
            plaintext (str): The text to encrypt

        Returns:
            str: Base64-encoded ciphertext
        """
        # Convert string to bytes
        plaintext_bytes = plaintext.encode('utf-8')

        # Pad to multiple of 2 bytes (16 bits)
        padding_length = (2 - len(plaintext_bytes) % 2) % 2
        plaintext_bytes += bytes([padding_length] * padding_length)

        # Encrypt each 16-bit block
        ciphertext_bytes = bytearray()
        for i in range(0, len(plaintext_bytes), 2):
            # Get 16-bit block
            block = int.from_bytes(plaintext_bytes[i:i+2], 'big')
            block_binary = format(block, '016b')

            # Encrypt block
            encrypted_binary = self._encrypt_block(block_binary)
            encrypted_int = int(encrypted_binary, 2)

            # Add to ciphertext
            ciphertext_bytes.extend(encrypted_int.to_bytes(2, 'big'))

        # Return as Base64 string
        return base64.b64encode(bytes(ciphertext_bytes)).decode('ascii')

    def decrypt_string(self, ciphertext_b64):
        """
        Decrypt a Base64-encoded ciphertext.

        Args:
            ciphertext_b64 (str): Base64-encoded ciphertext

        Returns:
            str: Decrypted plaintext
        """
        # Decode from Base64
        ciphertext_bytes = base64.b64decode(ciphertext_b64)

        # Decrypt each 16-bit block
        plaintext_bytes = bytearray()
        for i in range(0, len(ciphertext_bytes), 2):
            # Get 16-bit block
            block = int.from_bytes(ciphertext_bytes[i:i+2], 'big')
            block_binary = format(block, '016b')

            # Decrypt block
            decrypted_binary = self._decrypt_block(block_binary)
            decrypted_int = int(decrypted_binary, 2)

            # Add to plaintext
            plaintext_bytes.extend(decrypted_int.to_bytes(2, 'big'))

        # Remove padding
        padding_length = plaintext_bytes[-1]
        if padding_length > 0 and padding_length <= 2:
            plaintext_bytes = plaintext_bytes[:-padding_length]

        # Convert back to string
        return plaintext_bytes.decode('utf-8')

    # Core encryption methods
    def __keyAddition(self, input_bin, key):
        return format(int(input_bin, 2) ^ int(key, 2), '016b')

    def __subNibbles(self, inputNibble):
        return self.__s_box[inputNibble]

    def __subNibbles_inv(self, inputNibble):
        return self.__inv_s_box[inputNibble]

    def __shiftRows(self, data):
        return data[0:4] + data[12:16] + data[8:12] + data[4:8]

    def __shiftRows_inv(self, data):
        return data[0:4] + data[12:16] + data[8:12] + data[4:8]

    def __mixColumns(self, ciphertext):
        c_nibbles = [int(ciphertext[i:i + 4], 2) for i in range(0, 16, 4)]
        m = [0] * 4
        LUT2 = ['0000', '0010', '0100', '0110', '1000', '1010', '1100', '1110',
                '0011', '0001', '0111', '0101', '1011', '1001', '1111', '1101']
        LUT3 = ['0000', '0011', '0110', '0101', '1100', '1111', '1010', '1001',
                '1011', '1000', '1101', '1110', '0111', '0100', '0001', '0010']

        m[0] = int(LUT3[c_nibbles[0]], 2) ^ int(LUT2[c_nibbles[1]], 2)
        m[1] = int(LUT2[c_nibbles[0]], 2) ^ int(LUT3[c_nibbles[1]], 2)
        m[2] = int(LUT3[c_nibbles[2]], 2) ^ int(LUT2[c_nibbles[3]], 2)
        m[3] = int(LUT2[c_nibbles[2]], 2) ^ int(LUT3[c_nibbles[3]], 2)

        return ''.join(format(m[i], '04b') for i in range(4))

    def __mixColumns_inv(self, decrypted):
        d_nibbles = [int(decrypted[i:i + 4], 2) for i in range(0, 16, 4)]
        m = [0] * 4
        LUT2 = ['0000', '0010', '0100', '0110', '1000', '1010', '1100', '1110',
                '0011', '0001', '0111', '0101', '1011', '1001', '1111', '1101']
        LUT3 = ['0000', '0011', '0110', '0101', '1100', '1111', '1010', '1001',
                '1011', '1000', '1101', '1110', '0111', '0100', '0001', '0010']

        m[0] = int(LUT3[d_nibbles[0]], 2) ^ int(LUT2[d_nibbles[1]], 2)
        m[1] = int(LUT2[d_nibbles[0]], 2) ^ int(LUT3[d_nibbles[1]], 2)
        m[2] = int(LUT3[d_nibbles[2]], 2) ^ int(LUT2[d_nibbles[3]], 2)
        m[3] = int(LUT2[d_nibbles[2]], 2) ^ int(LUT3[d_nibbles[3]], 2)

        return ''.join(format(m[i], '04b') for i in range(4))

    def __Round1(self, ciphertext):
        # Nibble substitution
        nibbles = [self.__subNibbles(int(ciphertext[i:i+4], 2)) for i in range(0, 16, 4)]
        ciphertext = ''.join(nibbles)
        # Shift rows
        ciphertext = self.__shiftRows(ciphertext)
        # Mix columns
        ciphertext = self.__mixColumns(ciphertext)
        # Key addition
        ciphertext = self.__keyAddition(ciphertext, self.K1)
        return ciphertext

    def __Round2(self, ciphertext):
        # Nibble substitution
        nibbles = [self.__subNibbles(int(ciphertext[i:i+4], 2)) for i in range(0, 16, 4)]
        ciphertext = ''.join(nibbles)
        # Shift rows
        ciphertext = self.__shiftRows(ciphertext)
        # Key addition
        ciphertext = self.__keyAddition(ciphertext, self.K2)
        return ciphertext

    def __Round1_inv(self, decrypted):
        # Shift rows
        decrypted = self.__shiftRows_inv(decrypted)
        # Inverse nibble substitution
        nibbles = [self.__subNibbles_inv(int(decrypted[i:i+4], 2)) for i in range(0, 16, 4)]
        decrypted = ''.join(nibbles)
        # Key addition
        decrypted = self.__keyAddition(decrypted, self.K1)
        return decrypted

    def __Round2_inv(self, decrypted):
        # Mix columns
        decrypted = self.__mixColumns_inv(decrypted)
        # Shift rows
        decrypted = self.__shiftRows_inv(decrypted)
        # Inverse nibble substitution
        nibbles = [self.__subNibbles_inv(int(decrypted[i:i+4], 2)) for i in range(0, 16, 4)]
        decrypted = ''.join(nibbles)
        # Key addition
        decrypted = self.__keyAddition(decrypted, self.K0)
        return decrypted

