# Analisis Klaim INA-CBG Edisi 2

![Python](https://img.shields.io/badge/Python-100%25-blue)
![Streamlit](https://img.shields.io/badge/Antarmuka-Streamlit-FF4B4B)
![Lisensi MIT](https://img.shields.io/badge/Lisensi-MIT-green)

Asisten kecerdasan buatan berbasis Python dan Streamlit yang dirancang untuk membantu analisis serta tanya jawab seputar klaim INA-CBG secara terarah. Sistem ini bekerja dalam ruang lingkup tertutup dan hanya menjawab pertanyaan berdasarkan basis data terstruktur yang telah dikurasi.

---

## Tentang Proyek

Proyek ini berfokus pada ketepatan informasi di bidang kesehatan dan rekam medis. Berbeda dengan asisten umum yang kerap memberikan jawaban bebas, aplikasi ini menerapkan pembatasan sumber data secara ketat menggunakan berkas `medical_database_structured2.json`. Jika pertanyaan pengguna berada di luar cakupan data tersebut, sistem tidak akan mengarang jawaban atau berspekulasi.

## Fitur Utama

- **Ruang Lingkup Data Terbatas:** Seluruh jawaban bersumber murni dari basis data yang telah ditentukan pada proyek ini.
- **Mencegah Jawaban di Luar Konteks:** Sistem dirancang untuk menolak memberikan informasi yang tidak tercantum dalam basis data demi menjaga akurasi.
- **Basis Data JSON Terstruktur:** Pengetahuan disimpan dalam `medical_database_structured2.json` sehingga mudah diperbarui atau disesuaikan dengan kebutuhan regulasi.
- **Antarmuka Interaktif dan Riwayat Chat:** Dibangun dengan Streamlit serta dilengkapi panel Riwayat Chat untuk meninjau ulang percakapan.
- **Ringkas dan Mudah Dikembangkan:** Struktur kode sederhana dan telah menyertakan konfigurasi `.devcontainer` untuk kemudahan pengembangan ulang.

---

## Tampilan Aplikasi

<img src="https://github.com/user-attachments/assets/1eba1909-230c-403a-bdb5-067f2c842906" width="100%" alt="Tampilan utama Analisis Klaim INA-CBG Edisi 2">

- Akses Aplikasi: [Klik Sini](https://inacbg.streamlit.app)

---

## Struktur Repositori

```text
cbgs/
├── .devcontainer/
├── app.py
├── medical_database_structured2.json
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Cara Menjalankan secara Lokal

1. Salin repositori ke komputer Anda:
   ```bash
   git clone https://github.com/sukronjazuli/cbgs.git
   cd cbgs
   ```

2. Pasang seluruh pustaka yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```

3. Jalankan aplikasi Streamlit:
   ```bash
   streamlit run app.py
   ```

---

## Pengembangan Ulang dan Kontribusi

Repositori ini terbuka untuk diunduh, dipelajari, dan dikembangkan kembali. Anda dapat mengganti atau memperluas isi `medical_database_structured2.json` untuk menerapkan konsep asisten berlingkup terbatas ini pada kebutuhan domain lain. Silakan kirim *Issue* atau *Pull Request* apabila memiliki saran perbaikan maupun fitur tambahan.

## Pengembang

- **Sukron Jazuli** — [GitHub @sukronjazuli](https://github.com/sukronjazuli)
- Referensi terkait: [rmik.my.id](https://rmik.my.id)

## Lisensi

Proyek ini didistribusikan di bawah **Lisensi MIT**. Anda bebas menggunakan, menyalin, memodifikasi, dan mendistribusikan ulang kode ini dengan tetap mencantumkan pemberitahuan hak cipta asli. Detail lengkap tersedia pada berkas [LICENSE](LICENSE).

© 2026 Sukron Jazuli

.
.

MIT License

Copyright (c) 2026 Sukron Jazuli

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
