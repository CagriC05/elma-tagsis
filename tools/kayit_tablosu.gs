/**
 * Tağşiş Tespiti — analiz kayıt tablosu (Google Apps Script).
 *
 * Kurulum: Google E-Tablolar'da yeni tablo → Uzantılar → Apps Komut Dosyası → bu kodu yapıştır →
 * "kurulum" fonksiyonunu bir kez çalıştır → Dağıt → Yeni dağıtım → Web uygulaması
 * (Yürüten: Ben, Erişimi olan: Herkes) → çıkan .../exec adresini docs/config.json'a yaz.
 *
 * Uygulama her analizde numune başına bir satır gönderir; spektrum gönderilmez.
 * Bu adres yalnızca satır ekleyebilir; mevcut kayıtları okuyamaz ya da silemez.
 */
const SAYFA = "Kayıtlar";
const BASLIK = ["Zaman", "Gıda", "Model sürümü", "Dosya", "Parmak izi", "Tekrar", "Karar", "Tür", "Oran (%)",
  "± (%)", "Düşük güven", "Ölçüm tarihi", "Cihaz", "Red / uyarı nedeni"];
const EN_FAZLA_SATIR = 500;   // tek istekte

function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const veri = JSON.parse(e.postData.contents);
    const sh = sayfa_();
    const son = sh.getLastRow();
    // aynı dosya (aynı parmak izi) daha önce kaydedildiyse "Tekrar" işaretlenir; özetlerde sayılmaz
    const gorulen = new Set(son > 1 ? sh.getRange(2, 5, son - 1, 1).getValues().map(r => String(r[0])).filter(String) : []);
    const zaman = new Date();
    const satirlar = (veri.rows || []).slice(0, EN_FAZLA_SATIR).map(r => {
      const tekrar = r.hash && gorulen.has(r.hash);
      if (r.hash) gorulen.add(r.hash);
      return [zaman, m_(r.product), m_(r.version), m_(r.file), m_(r.hash), tekrar ? "evet" : "", m_(r.verdict), m_(r.type),
        s_(r.level), s_(r.interval), r.low ? "evet" : "", m_(r.measured), m_(r.serial), m_(r.reason)];
    });
    if (satirlar.length) sh.getRange(son + 1, 1, satirlar.length, BASLIK.length).setValues(satirlar);
    return ContentService.createTextOutput(JSON.stringify({ ok: true, n: satirlar.length })).setMimeType(ContentService.MimeType.JSON);
  } catch (err) {
    return ContentService.createTextOutput(JSON.stringify({ ok: false, hata: String(err) })).setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}

// Bir kez çalıştırılır: kayıt sayfası, başlıklar ve dönemsel özet sayfası
function kurulum() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  ss.setSpreadsheetTimeZone("Europe/Istanbul");
  const sh = sayfa_();
  sh.getRange(1, 1, 1, BASLIK.length).setValues([BASLIK]).setFontWeight("bold");
  sh.setFrozenRows(1);
  sh.getRange("A:A").setNumberFormat("yyyy-mm-dd hh:mm");

  const oz = ss.getSheetByName("Özet") || ss.insertSheet("Özet");
  oz.clear();
  const k = "'" + SAYFA + "'!A:N";
  const tekil = "where A is not null and not F = 'evet'";
  const bloklar = [
    ["Aylık numune sayısı (sonuca göre)", `select year(A), month(A)+1, count(D) ${tekil} group by year(A), month(A)+1 pivot G label year(A) 'Yıl', month(A)+1 'Ay'`],
    ["Çeyreklik numune sayısı (sonuca göre)", `select year(A), quarter(A), count(D) ${tekil} group by year(A), quarter(A) pivot G label year(A) 'Yıl', quarter(A) 'Çeyrek'`],
    ["Yıllık numune sayısı (gıdaya göre)", `select year(A), count(D) ${tekil} group by year(A) pivot B label year(A) 'Yıl'`],
    ["Tağşişli / şüpheli bulunanlar (türe göre, aylık)", `select year(A), month(A)+1, count(D) ${tekil} and (G = 'tağşişli' or G = 'şüpheli') group by year(A), month(A)+1 pivot H label year(A) 'Yıl', month(A)+1 'Ay'`],
  ];
  let satir = 1;
  oz.getRange(satir, 1).setValue("Tekrar yüklenen dosyalar (Tekrar = evet) sayılmaz. Özel tarih aralığı için Kayıtlar sayfasında filtre kullanın.").setFontStyle("italic");
  satir += 2;
  bloklar.forEach(([ad, sorgu]) => {
    oz.getRange(satir, 1).setValue(ad).setFontWeight("bold");
    oz.getRange(satir + 1, 1).setFormula(`=IFERROR(QUERY(${k}, "${sorgu}", 1), "Henüz kayıt yok")`);
    satir += 22;
  });
  oz.setColumnWidth(1, 90);
}

function sayfa_() {
  const ss = SpreadsheetApp.getActiveSpreadsheet();
  return ss.getSheetByName(SAYFA) || ss.insertSheet(SAYFA, 0);
}

// metin alanı: uzunluk sınırı; = + - @ ile başlayan değerler formül olarak yorumlanmasın
function m_(v) {
  if (v === null || v === undefined) return "";
  let t = String(v).slice(0, 300);
  if (/^[=+\-@]/.test(t)) t = "'" + t;
  return t;
}

function s_(v) {
  const x = Number(v);
  return v === null || v === undefined || v === "" || !isFinite(x) ? "" : Math.round(x * 10) / 10;
}
