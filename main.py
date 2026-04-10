import cv2 as cv
import face_recognition
import numpy as np

from database import add_user, create_table, list_users

MATCH_TOLERANCE = 0.6
KAYIT_FOTO_SAYISI = 5


def karsilastir_kayitli_yuzler(tek_encoding):
    users = list_users()
    if not users:
        return None, None

    best_name = None
    best_dist = float("inf")
    for isim, vektorler in users:
        if not vektorler:
            continue
        mesafeler = face_recognition.face_distance(vektorler, tek_encoding)
        bu_kisi = float(np.min(mesafeler))
        if bu_kisi < best_dist:
            best_dist = bu_kisi
            best_name = isim

    if best_dist <= MATCH_TOLERANCE:
        return best_name, best_dist
    return None, best_dist


create_table()

face_cascade = cv.CascadeClassifier(
    cv.data.haarcascades + "haarcascade_frontalface_default.xml"
)

capture = cv.VideoCapture("İSTEDİGİNİZ_GİBİ")
last_frame = None

# True iken s = tanıma değil, kayıt karesi ekler
kayit_modu = False
kayit_vektorleri = []

while True:
    success, frame = capture.read()
    if not success:
        continue

    gri = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    yuzler = face_cascade.detectMultiScale(
        gri,
        scaleFactor=1.2,
        minNeighbors=5,
        minSize=(48, 48),
    )
    for (x, y, w, h) in yuzler:
        cv.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv.imshow("kare", frame)
    last_frame = frame

    k = cv.waitKey(1) & 0xFF

    if kayit_modu and k == ord("c"):
        kayit_modu = False
        kayit_vektorleri = []
        print("Kayıt iptal edildi.")
        continue

    if k == ord("s"):
        if last_frame is None:
            continue
        rgb = cv.cvtColor(last_frame, cv.COLOR_BGR2RGB)
        encodings = face_recognition.face_encodings(rgb)
        if not encodings:
            print("Karede yüz bulunamadı.")
            continue

        yuz = encodings[0]

        if kayit_modu:
            kayit_vektorleri.append(yuz)
            n = len(kayit_vektorleri)
            print(f"Kayıt karesi {n}/{KAYIT_FOTO_SAYISI} (farklı açı deneyin).")
            if n >= KAYIT_FOTO_SAYISI:
                ad = input("İsim: ").strip()
                if ad:
                    add_user(ad, *kayit_vektorleri[:KAYIT_FOTO_SAYISI])
                    print(f"'{ad}' {KAYIT_FOTO_SAYISI} kare ile kaydedildi.")
                kayit_modu = False
                kayit_vektorleri = []
            continue

        isim, mesafe = karsilastir_kayitli_yuzler(yuz)

        if isim is not None and mesafe is not None:
            print(f"Eşleşme: {isim} (mesafe={mesafe:.3f})")
        elif mesafe is None:
            print("Veritabanında kayıtlı yüz yok.")
            cevap = input("Yeni kullanıcı kaydı başlasın mı? (e/h): ").strip().lower()
            if cevap == "e":
                kayit_modu = True
                kayit_vektorleri = []
                print(
                    f"Pencereyi seç, {KAYIT_FOTO_SAYISI} kez 's' ile kare ver "
                    "(farklı açılar). İptal: 'c'. "
                )
        else:
            print(
                f"Tanınmadı (en yakın mesafe={mesafe:.3f}, limit={MATCH_TOLERANCE}). "
                "Kayıtlı biri değil veya aydınlatma/açı farkı yüksek."
            )
            cevap = input("Yeni kullanıcı olarak kayıt (5 kare)? (e/h): ").strip().lower()
            if cevap == "e":
                kayit_modu = True
                kayit_vektorleri = []
                print(
                    f"Pencereyi seç, {KAYIT_FOTO_SAYISI} kez 's' ile kare ver "
                    "(farklı açılar). İptal: 'c'. "
                )

    if k == ord("q"):
        break

capture.release()
cv.destroyAllWindows()
