/*
  GHI CHU THUYET TRINH:
  - File nay la giao dien React chinh cua he thong.
  - Nguoi dung chon video, chon che do hoc thuat/thuc tien, cau hinh nguong va upload len backend.
  - Frontend goi API backend, hien thi stream /video-feed, thong ke, su kien, anh bang chung va trang thai canh bao.
  - Khi bao cao, noi ngan gon: "App.jsx la man hinh dieu khien cua he thong smart surveillance".
*/
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import './index.css';

const API_BASE = 'http://localhost:8000';
const ACADEMIC_CLASSES = '0';
const PRACTICAL_CLASSES = '0,1,2,3,5,7,16,24,26,28';

const STATUS = {
  IDLE: 'idle',
  UPLOADING: 'uploading',
  STREAMING: 'streaming',
  ERROR: 'error',
};

const STATUS_LABEL = {
  [STATUS.IDLE]: 'SẴN SÀNG',
  [STATUS.UPLOADING]: 'ĐANG TẢI',
  [STATUS.STREAMING]: 'ĐANG GIÁM SÁT',
  [STATUS.ERROR]: 'LỖI',
};

const EMPTY_STATS = {
  fps: 0,
  current_people: 0,
  total_frames: 0,
  total_anomalies: 0,
  anomaly_ratio: 0,
  current_anomaly_score: 0,
  practical_alert: {
    vehicle_count: 0,
    animal_count: 0,
    roi_person_count: 0,
    roi_vehicle_count: 0,
    roi_animal_count: 0,
    diagnosis: '',
  },
  events: [],
};

function makeStreamUrl(endpoint, params) {
  // Tao URL stream cho the <img>.
  // Moi cau hinh tren UI (mode, nguong, ROI, class YOLO...) duoc dua vao query string
  // de backend biet can xu ly video theo cach nao.
  const query = new URLSearchParams({
    sharpen_level: String(params.sharpenLevel),
    enable_clahe: String(params.enableClahe),
    enable_denoise: String(params.enableDenoise),
    interpolation: params.interpolation,
    anomaly_threshold: String(params.anomalyThreshold),
    alert_threshold: String(params.alertThreshold),
    heatmap_alpha: String(params.heatmapAlpha),
    enable_detail_enhance: String(params.enableDetailEnhance),
    target_width: String(params.targetWidth),
    classes: params.classes,
    mode: params.mode,
    roi_zone: params.roiZone,
  });
  return `${API_BASE}/${endpoint}?${query.toString()}`;
}

function Clock() {
  const [date, setDate] = useState(new Date());

  useEffect(() => {
    const timer = setInterval(() => setDate(new Date()), 1000);
    return () => clearInterval(timer);
  }, []);

  return (
    <span className="pill">
      {date.toLocaleDateString('vi-VN')} {date.toLocaleTimeString('vi-VN', { hour12: false })}
    </span>
  );
}

function shortDiagnosis(text) {
  if (!text) return '';
  const clean = cleanVietnameseText(text)
    .replace(/\s+/g, ' ')
    .replace(/Gemini API error.*$/i, 'Gemini chưa phân tích được ảnh.')
    .trim();
  return clean.length > 170 ? `${clean.slice(0, 170)}...` : clean;
}

function cleanVietnameseText(text) {
  // Sua nhanh cac chu bi loi font tra ve tu backend/log cu.
  // Phan nay chi de hien thi tren UI dep hon, khong anh huong pipeline AI.
  return String(text || '')
    .replaceAll('Cáº£nh bĂ¡o', 'Cảnh báo')
    .replaceAll('nghi váº¥n', 'nghi vấn')
    .replaceAll('hĂ nh vi', 'hành vi')
    .replaceAll('báº¥t thÆ°á»ng', 'bất thường')
    .replaceAll('máº¡nh', 'mạnh')
    .replaceAll('cáº§n', 'cần')
    .replaceAll('kiá»ƒm tra', 'kiểm tra')
    .replaceAll('trung bĂ¬nh', 'trung bình')
    .replaceAll('chuyá»ƒn Ä‘á»™ng', 'chuyển động')
    .replaceAll('tháº¥p', 'thấp')
    .replaceAll('cĂ³ nhiá»u', 'có nhiều')
    .replaceAll('Ä‘á»‘i tÆ°á»£ng', 'đối tượng')
    .replaceAll('dáº¥u hiá»‡u', 'dấu hiệu')
    .replaceAll('xĂ¡c minh', 'xác minh')
    .replaceAll('báº±ng camera', 'bằng camera')
    .replaceAll('cháº¡y nhanh', 'chạy nhanh')
    .replaceAll('khung hĂ¬nh', 'khung hình')
    .replaceAll('tĂ¬nh huá»‘ng', 'tình huống');
}

function geminiGuideReply(question, context) {
  const text = question.toLowerCase();
  if (text.includes('demo') || text.includes('trình bày') || text.includes('cô')) {
    return 'Khi demo, bạn nên chạy Học thuật trước để nói phần nền tảng AI phát hiện bất thường. Sau đó chuyển sang Thực tiễn để giải thích hệ thống áp dụng vào camera Việt Nam: tự chọn ROI, theo dõi người/xe/vật nuôi, ghi sự cố, chụp ảnh, phân tích AI và gửi Gmail cảnh báo.';
  }
  if (text.includes('gmail') || text.includes('mail') || text.includes('gửi')) {
    return 'Để gửi Gmail: mở Cảnh báo Gmail/Gemini, nhập Gmail nhận cảnh báo, bật Gửi Gmail khi cảnh báo, bấm Lưu cảnh báo rồi bấm Test gửi Gmail. Khi có sự cố thực tế, app sẽ gửi email kèm ảnh snapshot và nội dung phân tích.';
  }
  if (text.includes('sự cố') || text.includes('ảnh') || text.includes('snapshot')) {
    return 'Khung Sự cố dùng để xem các cảnh báo đã ghi lại. Bấm bong bóng Sự cố để mở tab lớn, xem danh sách đầy đủ, ảnh preview, nội dung phân tích và mở ảnh lớn trong tab mới.';
  }
  if (text.includes('học thuật') || text.includes('academic')) {
    return 'Chế độ Học thuật dùng để demo đúng kiến thức nền: phát hiện bất thường trong video, điểm AI, số khung, tỷ lệ sự cố và luồng xử lý video. Phần này nên nói là mô hình nền tảng để chứng minh thuật toán hoạt động.';
  }
  if (text.includes('thực tiễn') || text.includes('practical') || text.includes('roi')) {
    return 'Chế độ Thực tiễn là phần ứng dụng vào camera Việt Nam. App tự chọn ROI theo video, theo dõi người/xe/vật nuôi, nhận diện hành vi nghi vấn, lưu sự cố, phân tích AI, chụp ảnh và gửi Gmail cảnh báo.';
  }
  if (text.includes('chức năng') || text.includes('ứng dụng') || text.includes('app')) {
    return 'Ứng dụng có các chức năng chính: tải video/webcam, chọn Học thuật hoặc Thực tiễn, phát hiện bất thường bằng AI, theo dõi ROI, ghi danh sách sự cố, xem ảnh snapshot, phân tích hành vi bằng AI, gửi Gmail cảnh báo và xuất báo cáo demo.';
  }
  if (text.includes('trạng thái') || text.includes('hiện tại')) {
    return `Hiện tại app đang ở chế độ ${context.mode === 'practical' ? 'Thực tiễn' : 'Học thuật'}, trạng thái ${context.status}, đã ghi nhận ${context.anomalyCount} sự cố. Nếu demo, hãy kiểm tra video đã chọn, bấm Chạy AI, rồi mở bong bóng Sự cố để xem bằng chứng.`;
  }
  return 'Bạn có thể hỏi tôi về cách demo, cách dùng chế độ Học thuật/Thực tiễn, cách gửi Gmail, cách xem sự cố hoặc cách giải thích chức năng ứng dụng. Gợi ý nhanh: “demo như thế nào?”, “chế độ thực tiễn làm gì?”, “cách gửi Gmail?”.';
}

export default function App() {
  // State chinh cua giao dien:
  // - status: trang thai app (idle/uploading/streaming/error).
  // - file/useWebcam: nguon video dau vao.
  // - streamUrl: URL multipart stream backend tra ve.
  // - stats/events: thong ke va su kien bat thuong lay tu backend.
  const [status, setStatus] = useState(STATUS.IDLE);
  const [file, setFile] = useState(null);
  const [useWebcam, setUseWebcam] = useState(false);
  const [isDragOver, setIsDragOver] = useState(false);
  const [streamUrl, setStreamUrl] = useState('');
  const [uploadProgress, setUploadProgress] = useState(0);
  const [stats, setStats] = useState(EMPTY_STATS);
  const [toast, setToast] = useState(null);
  const [error, setError] = useState('');
  const [advanced, setAdvanced] = useState(false);
  const [reportOpen, setReportOpen] = useState(false);
  const [incidentOpen, setIncidentOpen] = useState(false);
  const [incidentEvents, setIncidentEvents] = useState([]);
  const [chatOpen, setChatOpen] = useState(false);
  const [chatInput, setChatInput] = useState('');
  const [chatLoading, setChatLoading] = useState(false);
  const [chatMessages, setChatMessages] = useState([
    {
      role: 'assistant',
      text: 'Chào bạn, tôi là Grok Chat hỗ trợ demo. Bạn có thể hỏi cách dùng app, chức năng từng chế độ, cách gửi Gmail hoặc cách trình bày với cô.',
    },
  ]);

  const [mode, setMode] = useState('academic');
  const [classes, setClasses] = useState(ACADEMIC_CLASSES);
  const [roiZone, setRoiZone] = useState('auto');
  const [targetWidth, setTargetWidth] = useState(640);
  const [alertThreshold, setAlertThreshold] = useState(0.25);
  const [anomalyThreshold, setAnomalyThreshold] = useState(0.025);
  const [sharpenLevel, setSharpenLevel] = useState(0);
  const [enableClahe, setEnableClahe] = useState(false);
  const [enableDenoise, setEnableDenoise] = useState(false);
  const [enableDetailEnhance, setEnableDetailEnhance] = useState(false);
  const [alertEmail, setAlertEmail] = useState('');
  const [emailEnabled, setEmailEnabled] = useState(true);
  const [geminiEnabled, setGeminiEnabled] = useState(true);
  const [alertConfigStatus, setAlertConfigStatus] = useState(null);

  const fileInputRef = useRef(null);
  const toastTimerRef = useRef(null);
  const chatEndRef = useRef(null);

  const params = useMemo(() => ({
    // Gom tat ca cau hinh UI thanh mot object on dinh.
    // makeStreamUrl se dua object nay thanh query string gui cho backend.
    sharpenLevel,
    enableClahe,
    enableDenoise,
    interpolation: 'linear',
    anomalyThreshold,
    alertThreshold,
    heatmapAlpha: 0.25,
    enableDetailEnhance,
    targetWidth,
    classes,
    mode,
    roiZone,
  }), [
    sharpenLevel,
    enableClahe,
    enableDenoise,
    anomalyThreshold,
    alertThreshold,
    enableDetailEnhance,
    targetWidth,
    classes,
    mode,
    roiZone,
  ]);

  const score = Number(stats.current_anomaly_score || 0);
  const anomalyCount = Number(stats.total_anomalies || 0);
  const hasAlert = score >= alertThreshold || anomalyCount > 0;

  useEffect(() => {
    document.body.classList.toggle('practical-body', mode === 'practical');
    return () => document.body.classList.remove('practical-body');
  }, [mode]);

  const notify = useCallback((message, type = 'info') => {
    clearTimeout(toastTimerRef.current);
    setToast({ message, type });
    toastTimerRef.current = setTimeout(() => setToast(null), 3500);
  }, []);

  useEffect(() => {
    // Khi dang streaming, frontend hoi backend /stats moi 2 giay.
    // Video stream van chay rieng qua <img>, con stats chi la du lieu phu de hien thi dashboard.
    if (status !== STATUS.STREAMING) {
      setStats(EMPTY_STATS);
      return;
    }

    let stopped = false;
    const loadStats = async () => {
      try {
        const response = await fetch(`${API_BASE}/stats`);
        if (!stopped && response.ok) setStats(await response.json());
      } catch {
        // Stats are secondary; do not stop the video stream for this.
      }
    };

    loadStats();
    const timer = setInterval(loadStats, 2000);
    return () => {
      stopped = true;
      clearInterval(timer);
    };
  }, [status]);

  useEffect(() => {
    // Khi bat dau stream hoac doi cau hinh, tao lai URL stream.
    // Trinh duyet se tu doc multipart JPEG tu endpoint /video-feed hoac /stream.
    if (status !== STATUS.STREAMING) return;
    const endpoint = useWebcam ? 'stream' : 'video-feed';
    setStreamUrl(makeStreamUrl(endpoint, params));
  }, [status, useWebcam, params]);

  useEffect(() => {
    // Tai cau hinh Gmail/Gemini hien tai tu backend.
    // Neu backend loi thi app van demo AI binh thuong, chi mat phan email.
    let stopped = false;
    const loadAlertConfig = async () => {
      try {
        const response = await fetch(`${API_BASE}/alert-config`);
        if (!response.ok) return;
        const data = await response.json();
        if (stopped) return;
        setAlertEmail(data.email_to || '');
        setEmailEnabled(Boolean(data.email_enabled));
        setGeminiEnabled(Boolean(data.gemini_enabled));
        setAlertConfigStatus(data);
      } catch {
        // Alert config is optional for the main demo flow.
      }
    };
    loadAlertConfig();
    return () => {
      stopped = true;
    };
  }, []);

  useEffect(() => {
    if (chatOpen) {
      chatEndRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }
  }, [chatMessages, chatLoading, chatOpen]);

  const chooseFile = nextFile => {
    // Nguoi dung chon file video tu may.
    // Sau khi chon file, app se tat webcam mode va san sang upload len backend.
    if (!nextFile) return;
    setFile(nextFile);
    setUseWebcam(false);
    notify(`Đã chọn: ${nextFile.name}`, 'success');
  };

  const uploadVideo = () => new Promise((resolve, reject) => {
    // Upload video bang XMLHttpRequest de co upload progress.
    // Backend endpoint nhan file la POST /upload-video.
    const formData = new FormData();
    formData.append('file', file);

    const xhr = new XMLHttpRequest();
    xhr.open('POST', `${API_BASE}/upload-video`);
    xhr.upload.onprogress = event => {
      if (event.lengthComputable) {
        setUploadProgress(Math.round((event.loaded / event.total) * 100));
      }
    };
    xhr.onload = () => {
      if (xhr.status < 300) resolve();
      else reject(new Error(`Backend báo lỗi ${xhr.status}`));
    };
    xhr.onerror = () => reject(new Error('Không kết nối được backend port 8000'));
    xhr.send(formData);
  });

  const start = async () => {
    // Nut "Chay AI" goi ham nay.
    // Neu webcam: mo stream truc tiep.
    // Neu file video: upload len backend truoc, sau do mo /video-feed.
    setError('');
    setUploadProgress(0);

    if (useWebcam) {
      setStreamUrl(makeStreamUrl('stream', params));
      setStatus(STATUS.STREAMING);
      return;
    }

    if (!file) {
      notify('Hãy chọn video trước.', 'warning');
      return;
    }

    setStatus(STATUS.UPLOADING);
    try {
      await uploadVideo();
      setStreamUrl(makeStreamUrl('video-feed', params));
      setStatus(STATUS.STREAMING);
      notify('Đã khởi động AI.', 'success');
    } catch (err) {
      setError(err.message);
      setStatus(STATUS.ERROR);
      notify(err.message, 'warning');
    }
  };

  const stop = () => {
    setStatus(STATUS.IDLE);
    setStreamUrl('');
    setUploadProgress(0);
  };

  const resetSession = async () => {
    // Reset demo: xoa thong ke hien tai va yeu cau backend xoa lich su su kien.
    try {
      await fetch(`${API_BASE}/reset-session`, { method: 'POST' });
      setStats(EMPTY_STATS);
      setIncidentEvents([]);
      notify('Đã làm sạch phiên.', 'success');
    } catch {
      notify('Không reset được phiên.', 'warning');
    }
  };

  const openIncidents = async () => {
    // Mo tab su co va tai danh sach event tu database backend.
    // Neu API loi, fallback sang events co san trong stats.
    setIncidentOpen(true);
    try {
      const response = await fetch(`${API_BASE}/events`);
      if (response.ok) {
        setIncidentEvents(await response.json());
      } else {
        setIncidentEvents(stats.events || []);
      }
    } catch {
      setIncidentEvents(stats.events || []);
    }
  };

  const sendChatMessage = async (message = chatInput) => {
    // Chat huong dan demo.
    // Uu tien goi backend Gemini; neu API loi thi dung cau tra loi fallback trong frontend.
    const clean = message.trim();
    if (!clean) return;
    const context = { mode, status: STATUS_LABEL[status], anomalyCount };
    const fallbackReply = geminiGuideReply(clean, context);
    setChatMessages(current => [
      ...current,
      { role: 'user', text: clean },
    ]);
    setChatInput('');
    setChatOpen(true);
    setChatLoading(true);
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 6000);
    try {
      const response = await fetch(`${API_BASE}/gemini-chat`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        signal: controller.signal,
        body: JSON.stringify({
          message: clean,
          mode,
          status: STATUS_LABEL[status],
          anomaly_count: anomalyCount,
        }),
      });
      const data = await response.json().catch(() => ({}));
      const apiReply = response.ok && data.reply ? String(data.reply) : '';
      const isApiFallback = apiReply.includes('HTTP') || apiReply.includes('chưa trả lời được') || apiReply.includes('chưa thể gọi');
      const reply = apiReply && !isApiFallback ? apiReply : fallbackReply;
      setChatMessages(current => [...current, { role: 'assistant', text: reply }]);
    } catch {
      setChatMessages(current => [...current, { role: 'assistant', text: fallbackReply }]);
    } finally {
      clearTimeout(timeoutId);
      setChatLoading(false);
    }
  };

  const saveAlertConfig = async () => {
    // Luu Gmail nhan canh bao va trang thai bat/tat Gemini/email vao backend .env.
    try {
      const response = await fetch(`${API_BASE}/alert-config`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          email_to: alertEmail,
          email_enabled: emailEnabled,
          gemini_enabled: geminiEnabled,
        }),
      });
      if (!response.ok) throw new Error(`Backend báo lỗi ${response.status}`);
      const data = await response.json();
      setAlertEmail(data.email_to || '');
      notify('Đã lưu cấu hình cảnh báo Gmail/Gemini.', 'success');
    } catch (err) {
      notify(err.message || 'Không lưu được cấu hình cảnh báo.', 'warning');
    }
  };

  const sendTestEmail = async () => {
    // Nut test email dung de kiem tra cau hinh SMTP truoc khi demo that.
    // Backend se tao mot event gia lap va gui thu Gmail canh bao.
    try {
      const response = await fetch(`${API_BASE}/test-email-alert`, { method: 'POST' });
      const data = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(data.message || `Backend báo lỗi ${response.status}`);
      notify(data.message || 'Đã gửi thử Gmail cảnh báo.', 'success');
    } catch (err) {
      notify(err.message || 'Không gửi thử được Gmail.', 'warning');
    }
  };

  const setAcademicMode = () => {
    // Che do hoc thuat: pipeline theo de tai
    // YOLOv8 person tracking + AutoEncoder segmentation tren Avenue.
    setMode('academic');
    setClasses(ACADEMIC_CLASSES);
  };

  const setPracticalMode = () => {
    // Che do thuc tien: phan mo rong cho video camera doi thuc.
    // Mo them class xe/vat nuoi/do vat, ROI va canh bao email.
    setMode('practical');
    setClasses(PRACTICAL_CLASSES);
    setRoiZone('auto');
  };

  return (
    <div className={`app-shell ${mode === 'practical' ? 'practical-shell' : ''}`}>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">AI</div>
          <div>
            <h1>Nexus Surveillance</h1>
              <p>Giám sát video mượt, rõ và giữ nguyên backend AI</p>
          </div>
        </div>

        <div className="top-status">
          <span className="pill"><span className={`dot ${status === STATUS.STREAMING ? 'live' : ''}`} />{STATUS_LABEL[status]}</span>
          <span className="pill"><span className={`dot ${hasAlert ? 'alert' : ''}`} />{hasAlert ? 'CẢNH BÁO' : 'BÌNH THƯỜNG'}</span>
          <Clock />
        </div>
      </header>

      <div className={`workspace ${mode === 'practical' ? 'practical-layout' : ''}`}>
        <aside className="side">
          <section className="card">
            <div className="card-head"><h2>Nguồn vào</h2></div>
            <div className="card-body stack">
              <button
                className={`btn block ${useWebcam ? 'primary' : ''}`}
                disabled={status === STATUS.STREAMING || status === STATUS.UPLOADING}
                onClick={() => {
                  setUseWebcam(value => !value);
                  setFile(null);
                }}
              >
                {useWebcam ? 'Webcam đã bật' : 'Dùng webcam'}
              </button>

              {!useWebcam && (
                <div
                  className={`drop ${isDragOver ? 'hot' : ''} ${file ? 'has-file' : ''}`}
                  onClick={() => fileInputRef.current?.click()}
                  onDragOver={event => {
                    event.preventDefault();
                    setIsDragOver(true);
                  }}
                  onDragLeave={() => setIsDragOver(false)}
                  onDrop={event => {
                    event.preventDefault();
                    setIsDragOver(false);
                    chooseFile(event.dataTransfer.files?.[0]);
                  }}
                >
                  <div>
                    <strong>VIDEO</strong>
                    <p className="drop-title">Kéo thả hoặc click</p>
                    <p className="drop-subtitle">MP4, AVI, MOV, WebM</p>
                    {file && <span className="file-chip">{file.name}</span>}
                  </div>
                </div>
              )}

              <input
                ref={fileInputRef}
                className="input"
                type="file"
                accept="video/*"
                hidden
                onChange={event => chooseFile(event.target.files?.[0])}
              />
            </div>
          </section>

          <section className="card">
            <div className="card-head"><h2>Chế độ AI</h2></div>
            <div className="card-body stack">
              <div className="mode-grid">
                <button className={`mode ${mode === 'academic' ? 'active' : ''}`} disabled={status !== STATUS.IDLE} onClick={setAcademicMode}>
                  <strong>Học thuật</strong>
                  <span>Bắt hành động bất thường</span>
                </button>
                <button className={`mode ${mode === 'practical' ? 'active' : ''}`} disabled={status !== STATUS.IDLE} onClick={setPracticalMode}>
                  <strong>Thực tiễn</strong>
                  <span>ROI, người, xe, vật nuôi</span>
                </button>
              </div>

              {mode === 'practical' && (
                <div className="field">
                  <label>Vùng ROI</label>
                  <select className="select" value={roiZone} onChange={event => setRoiZone(event.target.value)} disabled={status !== STATUS.IDLE}>
                    <option value="auto">Tự động</option>
                    <option value="fence">Hàng rào</option>
                    <option value="gate">Cổng chính</option>
                    <option value="all">Toàn khung hình</option>
                  </select>
                </div>
              )}
            </div>
          </section>

          {mode === 'practical' && (
            <details className="card practical-only practical-collapse">
              <summary>Cảnh báo Gmail/Gemini</summary>
              <div className="card-body practical-collapse-body">
                <div className="alert-config">
                  <div className="field">
                    <label>Gmail nhận cảnh báo</label>
                    <input
                      className="input"
                      type="email"
                      value={alertEmail}
                      onChange={event => setAlertEmail(event.target.value)}
                      placeholder="email@example.com"
                      disabled={status !== STATUS.IDLE}
                    />
                  </div>
                  <div className="check-list compact">
                    <label className="check"><input type="checkbox" checked={geminiEnabled} disabled={status !== STATUS.IDLE} onChange={event => setGeminiEnabled(event.target.checked)} />Gemini phân tích ảnh</label>
                    <label className="check"><input type="checkbox" checked={emailEnabled} disabled={status !== STATUS.IDLE} onChange={event => setEmailEnabled(event.target.checked)} />Gửi Gmail khi cảnh báo</label>
                  </div>
                  <div className="alert-actions">
                    <button className="btn block" disabled={status !== STATUS.IDLE} onClick={saveAlertConfig}>Lưu cảnh báo</button>
                    <button className="btn block" onClick={sendTestEmail}>Gửi thử Gmail</button>
                  </div>
                  <p className="mini">
                    {alertConfigStatus?.gemini_key_configured ? 'Gemini đã cấu hình' : 'Chưa có Gemini key'} · {alertConfigStatus?.smtp_password_configured ? 'Gmail đã cấu hình' : 'Chưa có mật khẩu Gmail'}
                  </p>
                </div>
              </div>
            </details>
          )}

          <section className="card">
            <div className="card-head"><h2>Điều khiển</h2></div>
            <div className="card-body stack">
              {status === STATUS.STREAMING ? (
                <button className="btn danger block" onClick={stop}>Dừng giám sát</button>
              ) : (
                <button className="btn primary block" disabled={status === STATUS.UPLOADING || (!file && !useWebcam)} onClick={start}>Chạy AI</button>
              )}

              {status === STATUS.UPLOADING && (
                <div className="stack">
                  <div className="mini">Đang tải lên: {uploadProgress}%</div>
                  <div className="progress"><span style={{ width: `${uploadProgress}%` }} /></div>
                </div>
              )}

              {mode === 'practical' && (
                <button className="btn block practical-test" onClick={sendTestEmail}>Test gửi Gmail</button>
              )}
              <button className="btn block" onClick={() => setAdvanced(value => !value)}>{advanced ? 'Ẩn cài đặt' : 'Cài đặt nâng cao'}</button>
              <button className="btn block" onClick={() => setReportOpen(true)}>Báo cáo</button>
            </div>
          </section>

          {advanced && (
            <section className="card">
              <div className="card-head"><h2>Hiệu năng</h2></div>
              <div className="card-body stack">
                <div className="field">
                  <label>Độ phân giải</label>
                  <select className="select" value={targetWidth} onChange={event => setTargetWidth(Number(event.target.value))}>
                    <option value="640">Rõ để báo cáo - 640px</option>
                    <option value="512">Cân bằng - 512px</option>
                    <option value="416">Nhanh - 416px</option>
                    <option value="384">Nhẹ - 384px</option>
                    <option value="0">Gốc</option>
                  </select>
                </div>

                <div className="field">
                  <label>Ngưỡng cảnh báo: {Math.round(alertThreshold * 100)}%</label>
                  <input className="input" type="range" min="0.05" max="0.8" step="0.01" value={alertThreshold} onChange={event => setAlertThreshold(Number(event.target.value))} />
                </div>

                <div className="field">
                  <label>Ngưỡng heatmap: {(anomalyThreshold * 100).toFixed(1)}%</label>
                  <input className="input" type="range" min="0.01" max="0.5" step="0.005" value={anomalyThreshold} onChange={event => setAnomalyThreshold(Number(event.target.value))} />
                </div>

                <div className="field">
                  <label>Độ sắc nét: {sharpenLevel.toFixed(1)}</label>
                  <input className="input" type="range" min="0" max="2" step="0.1" value={sharpenLevel} onChange={event => setSharpenLevel(Number(event.target.value))} />
                </div>

                <div className="field">
                  <label>YOLO classes</label>
                  <select className="select" value={classes} onChange={event => setClasses(event.target.value)}>
                    <option value={ACADEMIC_CLASSES}>Người</option>
                    <option value="0,1,2,3,5,7">Người và xe</option>
                    <option value={PRACTICAL_CLASSES}>CCTV phổ biến + vật nuôi</option>
                  </select>
                </div>

                <div className="check-list">
                  <label className="check"><input type="checkbox" checked={enableClahe} onChange={event => setEnableClahe(event.target.checked)} />Tăng tương phản</label>
                  <label className="check"><input type="checkbox" checked={enableDenoise} onChange={event => setEnableDenoise(event.target.checked)} />Khử nhiễu</label>
                  <label className="check"><input type="checkbox" checked={enableDetailEnhance} onChange={event => setEnableDetailEnhance(event.target.checked)} />Tăng chi tiết</label>
                </div>
              </div>
            </section>
          )}
        </aside>

        <main className="main">
          <section className={`viewer ${hasAlert ? 'alert' : ''}`}>
            {toast && <div className={`toast ${toast.type}`}>{toast.message}</div>}

            {status === STATUS.STREAMING && streamUrl ? (
              <>
                <img
                  className="feed"
                  src={streamUrl}
                  alt="AI stream"
                  decoding="async"
                  onError={() => {
                    setError('Mất tín hiệu stream từ backend.');
                    setStatus(STATUS.ERROR);
                  }}
                />
                <div className="hud left"><span className="rec" />REC</div>
                <div className="hud right">{mode.toUpperCase()}</div>
                <div className="hud bottom">{stats.fps || 0} FPS</div>
              </>
            ) : (
              <div className="empty-state">
                <div>
                  <h2>{status === STATUS.ERROR ? 'Lỗi stream' : status === STATUS.UPLOADING ? 'Đang chuẩn bị video' : 'Sẵn sàng giám sát'}</h2>
                  <p>{status === STATUS.ERROR ? error : file ? `Đã chọn ${file.name}` : 'Chọn video hoặc webcam để bắt đầu'}</p>
                </div>
              </div>
            )}
          </section>

          <section className="status-bar">
            <span className="mini">Backend: localhost:8000</span>
            <span className="mini">Classes: {classes}</span>
            <span className="mini">Độ phân giải: {targetWidth === 0 ? 'gốc' : `${targetWidth}px`}</span>
          </section>
        </main>

        <aside className="right">
          <section className="card">
            <div className="card-head"><h2>Phân tích</h2></div>
            <div className="card-body score">
              <div className="score-row">
                <span className="score-label">Điểm AI</span>
                <strong className={`score-value ${hasAlert ? 'alert' : ''}`}>{(score * 100).toFixed(1)}%</strong>
              </div>
              <div className="progress"><span style={{ width: `${Math.min(100, score * 100)}%` }} /></div>
              <span className="pill"><span className={`dot ${hasAlert ? 'alert' : 'live'}`} />{hasAlert ? 'CẢNH BÁO' : 'BÌNH THƯỜNG'}</span>
            </div>
          </section>

          <section className="card">
            <div className="card-head"><h2>Thông số</h2></div>
            <div className="card-body">
              <div className="kpis">
                <div className="kpi"><strong>{stats.total_frames || 0}</strong><span>Khung</span></div>
                <div className="kpi"><strong>{stats.current_people || 0}</strong><span>Người</span></div>
                <div className="kpi"><strong>{stats.fps || 0}</strong><span>FPS</span></div>
                <div className="kpi"><strong>{anomalyCount}</strong><span>Sự cố</span></div>
              </div>
              {mode === 'practical' && (
                <>
                  <div className="kpis practical-kpis">
                    <div className="kpi"><strong>{stats.practical_alert?.vehicle_count || 0}</strong><span>Xe</span></div>
                    <div className="kpi"><strong>{stats.practical_alert?.animal_count || 0}</strong><span>Vật nuôi</span></div>
                    <div className="kpi"><strong>{stats.practical_alert?.roi_person_count || 0}</strong><span>Người ROI</span></div>
                    <div className="kpi"><strong>{(stats.practical_alert?.roi_vehicle_count || 0) + (stats.practical_alert?.roi_animal_count || 0)}</strong><span>Xe/Vật ROI</span></div>
                  </div>
                  {stats.practical_alert?.diagnosis && (
                    <p className="mini practical-diagnosis">{stats.practical_alert.diagnosis}</p>
                  )}
                </>
              )}
            </div>
          </section>

          <section className="card">
            <div className="card-head">
              <h2>Sự cố</h2>
              <button className="btn" onClick={resetSession}>Reset</button>
            </div>
            <div className="card-body incident-card">
              <button className={`incident-bubble ${anomalyCount > 0 ? 'has-events' : ''}`} onClick={openIncidents}>
                <strong>{anomalyCount || 0}</strong>
                <span>{anomalyCount > 0 ? 'Mở bảng sự cố' : 'Chưa ghi nhận sự cố'}</span>
              </button>
              <div className="mini incident-hint">Bấm bong bóng để xem ảnh và toàn bộ lịch sử.</div>
            </div>
          </section>

          <section className="card gemini-chat-card">
            <button className="gemini-chat-bubble" onClick={() => setChatOpen(true)}>
              <strong>G</strong>
              <span>
                Grok Chat
                <small>Tư vấn cách dùng app</small>
              </span>
            </button>
          </section>
        </aside>
      </div>

      {chatOpen && (
        <div className="modal-backdrop" onMouseDown={event => {
          if (event.target === event.currentTarget) setChatOpen(false);
        }}>
          <div className="modal chat-modal">
            <div className="modal-head">
              <h2>Grok Chat hướng dẫn</h2>
              <button className="btn" onClick={() => setChatOpen(false)}>Đóng</button>
            </div>
            <div className="chat-modal-body">
              <div className="gemini-chat-log">
                {chatMessages.map((message, index) => (
                  <div key={`${message.role}-${index}`} className={`chat-message ${message.role}`}>
                    {message.text}
                  </div>
                ))}
                {chatLoading && <div className="chat-message assistant">Grok đang trả lời...</div>}
                <div ref={chatEndRef} />
              </div>
              <div className="chat-suggestions">
                <button type="button" onClick={() => sendChatMessage('Demo như thế nào?')}>Demo</button>
                <button type="button" onClick={() => sendChatMessage('Chức năng ứng dụng là gì?')}>Chức năng</button>
                <button type="button" onClick={() => sendChatMessage('Chế độ học thuật là gì?')}>Học thuật</button>
                <button type="button" onClick={() => sendChatMessage('Chế độ thực tiễn là gì?')}>Thực tiễn</button>
                <button type="button" onClick={() => sendChatMessage('Cách gửi Gmail?')}>Gmail</button>
              </div>
              <form className="chat-input-row" onSubmit={event => {
                event.preventDefault();
                sendChatMessage();
              }}>
                <input
                  className="input"
                  value={chatInput}
                  onChange={event => setChatInput(event.target.value)}
                  placeholder="Hỏi Grok cách dùng app..."
                />
                <button className="btn primary" type="submit">Gửi</button>
              </form>
            </div>
          </div>
        </div>
      )}

      {incidentOpen && (
        <div className="modal-backdrop" onMouseDown={event => {
          if (event.target === event.currentTarget) setIncidentOpen(false);
        }}>
          <div className="modal incident-modal">
            <div className="modal-head">
              <h2>Tab sự cố ({incidentEvents.length})</h2>
              <div className="row">
                <button className="btn" onClick={resetSession}>Reset</button>
                <button className="btn" onClick={() => setIncidentOpen(false)}>Đóng</button>
              </div>
            </div>
            <div className="incident-panel">
              {!incidentEvents || incidentEvents.length === 0 ? (
                <div className="empty-incident">
                  <strong>Chưa ghi nhận sự cố.</strong>
                  <span>Khi có cảnh báo, ảnh chụp và phân tích sẽ hiện ở đây.</span>
                </div>
              ) : (
                incidentEvents.map(event => (
                  <article key={event.id} className={`incident-item ${event.severity === 'HIGH' ? 'high' : ''}`}>
                    <div className="incident-media">
                      {event.snapshot_path ? (
                        <a href={`${API_BASE}${event.snapshot_path}`} target="_blank" rel="noreferrer">
                          <img src={`${API_BASE}${event.snapshot_path}`} alt={`Ảnh frame ${event.frame_index}`} />
                        </a>
                      ) : (
                        <div className="incident-no-image">Không có ảnh</div>
                      )}
                    </div>
                    <div className="incident-detail">
                      <div className="incident-title">
                        <strong>Frame #{event.frame_index}</strong>
                        <span>{(Number(event.anomaly_score || 0) * 100).toFixed(0)}%</span>
                      </div>
                      <p>{event.person_count} đối tượng · {event.severity || 'ALERT'}</p>
                      {event.diagnosis && <p className="event-diagnosis">{cleanVietnameseText(event.diagnosis)}</p>}
                      {event.snapshot_path && <a href={`${API_BASE}${event.snapshot_path}`} target="_blank" rel="noreferrer">Mở ảnh lớn</a>}
                    </div>
                  </article>
                ))
              )}
            </div>
          </div>
        </div>
      )}

      {reportOpen && (
        <div className="modal-backdrop" onMouseDown={event => {
          if (event.target === event.currentTarget) setReportOpen(false);
        }}>
          <div className="modal">
            <div className="modal-head">
              <h2>Báo cáo giám sát</h2>
              <button className="btn" onClick={() => setReportOpen(false)}>Đóng</button>
            </div>
            <div className="report-grid">
              <div className="kpi"><strong>{stats.total_frames || 0}</strong><span>Tổng khung</span></div>
              <div className="kpi"><strong>{anomalyCount}</strong><span>Sự cố</span></div>
              <div className="kpi"><strong>{(Number(stats.anomaly_ratio || 0)).toFixed(1)}%</strong><span>Tỷ lệ</span></div>
              <div className="kpi"><strong>{stats.fps || 0}</strong><span>FPS</span></div>
            </div>
            <div className="modal-foot">
              <button className="btn primary" onClick={() => window.print()}>In / Lưu PDF</button>
              <button className="btn" onClick={resetSession}>Làm sạch phiên</button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}


