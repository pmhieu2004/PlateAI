/* Presentation layer: all recognition values are supplied by the existing API. */
window.Studio = (() => {
  const el = id => document.getElementById(id);
  const paths = {
    grid:'<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
    spark:'<path d="m12 2 2.6 7.4L22 12l-7.4 2.6L12 22l-2.6-7.4L2 12l7.4-2.6Z"/>',
    camera:'<rect x="3" y="5" width="12" height="14" rx="2"/><path d="m15 10 6-4v12l-6-4"/>',
    shield:'<path d="m12 3 8 4v5c0 5-8 9-8 9s-8-4-8-9V7Z"/><path d="m8.5 12 2.5 2.5 4.5-5"/>',
    file:'<path d="M14 3H6a1 1 0 0 0-1 1v16a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V8Z"/><path d="M14 3v5h5M8 12h8M8 16h8"/>',
    chart:'<path d="M5 20V10M12 20V4M19 20v-7"/>',
    settings:'<path d="m9 3-.8 3-2.8 1-2.6 2 1.7 3-1.7 3 2.6 2 2.8 1 .8 3h6l.8-3 2.8-1 2.6-2-1.7-3 1.7-3-2.6-2-2.8-1L15 3Z"/><circle cx="12" cy="12" r="3"/>',
    logout:'<path d="M9 4H4v16h5M13 8l4 4-4 4M8 12h13"/>',
    layers:'<path d="m12 3 10 5-10 5L2 8Zm-10 9 10 5 10-5M2 16l10 5 10-5"/>',
    check:'<path d="m5 12 4 4L19 6"/>',
    target:'<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1"/>',
    upload:'<path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5"/>',
    bell:'<path d="M18 8a6 6 0 0 0-12 0c0 7-3 7-3 9h18c0-2-3-2-3-9m-9 12a3 3 0 0 0 6 0"/>',
    clock:'<circle cx="12" cy="12" r="9"/><path d="M12 7v5h4"/>',
    database:'<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 4 16 4 16 0V5M4 12c0 4 16 4 16 0"/>',
    expand:'<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/>',
    scan:'<path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5M7 9h10v6H7ZM2 12h20"/>'
  };
  function icons(root = document) {
    root.querySelectorAll('[data-icon]').forEach(node => {
      node.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true">${paths[node.dataset.icon] || paths.grid}</svg>`;
      node.setAttribute('aria-hidden', 'true');
    });
  }
  function text(id, value) { if (el(id)) el(id).textContent = value; }
  function percent(value) { return `${Math.round((Number(value) || 0) * 100)}%`; }
  function displayPlate(value) {
    const parts = /^(\d{2}[A-Z]{1,2})(\d{4,6})$/.exec(value || '');
    if (!parts) return value || 'Không đọc được';
    const serial = parts[2].length === 5 ? `${parts[2].slice(0,3)}.${parts[2].slice(3)}` : parts[2];
    return `${parts[1]}-${serial}`;
  }
  let previewUrls = [], selectedResult = null;
  function user(user) {
    const name = user.full_name || user.username || 'bạn';
    const initials = name.split(/\s+/).filter(Boolean).slice(-2).map(x => x[0]).join('').toUpperCase();
    text('greetingName', name); text('sidebarUser', name);
    text('userAvatar', initials); text('sidebarAvatar', initials);
    text('userRole', {admin:'Quản trị viên',operator:'Vận hành viên AI',auditor:'Kiểm toán viên'}[user.role] || user.role);
    text('engineStatus', 'AI Engine sẵn sàng'); text('connectionLabel', 'Hệ thống sẵn sàng');
  }
  const subtitles = {
    dashboard:'Tổng hợp trạng thái camera, AI và các tác vụ cần xử lý.',
    recognize:'Theo dõi bằng chứng nhận diện và từng bước xử lý biển số.',
    history:'Tra cứu kết quả, xác minh biển số và quản lý lịch sử nhận diện.',
    models:'Quản lý mô hình nhận diện và các ngưỡng xử lý AI.',
    cameras:'Quản lý nguồn đầu vào và nhận diện trực tiếp từ webcam.',
    quality:'Theo dõi độ tin cậy và trạng thái xác minh từ dữ liệu thực.'
  };
  function page(name) {
    text('pageSubtitle', subtitles[name]);
    el('studioActivity').classList.toggle('hidden', name !== 'recognize');
    document.querySelectorAll('.nav').forEach(node => {
      if (node.classList.contains('active')) node.setAttribute('aria-current', 'page');
      else node.removeAttribute('aria-current');
    });
    requestAnimationFrame(positionBox);
  }
  function dashboard(stats) {
    const total = Number(stats.total_results) || 0, pending = Number(stats.needs_review) || 0;
    const counts = stats.status_counts || {};
    const verified = ['confirmed','corrected','auto_accepted'].reduce((sum,key) => sum + (Number(counts[key]) || 0), 0);
    text('metricVerified', total ? `${Math.round(verified / total * 100)}%` : '—');
    text('reviewNavCount', pending); text('heroReviewCount', pending);
    text('metricLatency', total && Number.isFinite(stats.average_processing_ms) ? `${Math.round(stats.average_processing_ms).toLocaleString('vi-VN')} ms` : '—');
    el('reviewBell').classList.toggle('has-pending', pending > 0);
    el('reviewBell').title = `${pending} kết quả chờ hậu kiểm`;
    text('dashboardSummary', total ? `Hệ thống đang lưu trữ ${total.toLocaleString('vi-VN')} kết quả nhận diện với ${pending} kết quả cần hậu kiểm. Độ tin cậy OCR trung bình đạt ${percent(stats.average_ocr_confidence)}.` : 'Bắt đầu một lượt nhận diện mới. Tải ảnh hoặc kết nối camera, mọi kết quả và bằng chứng sẽ được lưu tại đây.');
    text('insightTitle', pending ? `Có ${pending} kết quả cần hậu kiểm` : 'Hàng đợi hậu kiểm đã sẵn sàng');
    text('insightText', pending ? 'Hãy ưu tiên kiểm tra các ảnh mờ, phản sáng hoặc chuỗi OCR chưa đầy đủ trước khi xác nhận.' : 'Các kết quả mới cần xác minh sẽ được đưa vào đây. Bạn có thể bắt đầu một lượt nhận diện mới tại Studio.');
    el('qualityBreakdown').replaceChildren();
    const labels = {pending:'Chờ hậu kiểm',confirmed:'Đã xác nhận',corrected:'Đã hiệu chỉnh',auto_accepted:'Tự động chấp nhận',rejected:'Không hợp lệ'};
    Object.entries(labels).forEach(([key,label]) => {
      const count = Number(counts[key]) || 0, row = document.createElement('div'); row.className='quality-row';
      row.innerHTML = '<div><span></span><b></b></div><div class="confidence-track"><span></span></div>';
      row.querySelector('span').textContent = label;
      row.querySelector('b').textContent = `${count} kết quả · ${total ? Math.round(count / total * 100) : 0}%`;
      row.querySelector('.confidence-track span').style.width = `${total ? count / total * 100 : 0}%`;
      el('qualityBreakdown').append(row);
    });
  }
  function cameras(items) {
    text('cameraNavCount', items.length);
    const container = el('dashboardCameras'); container.replaceChildren();
    if (!items.length) {
      const empty = document.createElement('div'); empty.className='empty';
      empty.textContent='Chưa có camera được cấu hình. Thêm nguồn đầu vào hoặc dùng webcam trong mục Nguồn đầu vào.';
      container.append(empty); return;
    }
    items.forEach(item => {
      const tile = document.createElement('div'); tile.className='camera-tile';
      tile.innerHTML='<div class="camera-title"><i data-icon="camera"></i><b></b></div><small></small><span class="camera-state"></span>';
      tile.querySelector('b').textContent=item.name;
      tile.querySelector('small').textContent=`${item.code} · ${item.fps_limit} FPS`;
      tile.querySelector('.camera-state').textContent=`Trạng thái cấu hình: ${item.status}`;
      container.append(tile);
    }); icons(container);
  }
  function resetAnalysis() {
    selectedResult=null; el('visionBox').classList.add('hidden');
    text('analysisPlate','Chưa có kết quả'); text('analysisStatus','Chờ xử lý'); el('analysisStatus').className='status-pill';
    ['analysisRaw','analysisNormalized','analysisConfidence'].forEach(id=>text(id,'—'));
    text('analysisColor','Màu biển: —'); text('analysisType','Bố cục: —'); text('analysisTiming','Thời gian xử lý: —');
    text('analysisCategory','Chưa đủ bằng chứng để phân loại'); text('analysisTextColor','Màu chữ: —');
    text('analysisDetector','Tọa độ và độ tin cậy từ mô hình phát hiện');
    el('analysisCrop').innerHTML='<i data-icon="scan"></i><span>Ảnh cắt sẽ hiển thị tại đây</span>'; icons(el('analysisCrop'));
    el('analysisConfidenceBar').style.width='0%'; el('studioDetailButton').disabled=true;
    confidenceGauge.style.setProperty('--ocr-score', '0%');
    notice('Bằng chứng từ dữ liệu thực','Kết quả AI và trạng thái xác minh xuất hiện sau khi xử lý ảnh.');
  }
  function showImage(src, name) {
    if (src) el('visionImage').src=src;
    else el('visionImage').removeAttribute('src');
    el('visionImage').classList.toggle('hidden', !src);
    el('visionPlaceholder').classList.toggle('hidden', Boolean(src));
    text('visionSourceName',name || 'Ảnh phương tiện');
  }
  function files(files) {
    previewUrls.forEach(url=>URL.revokeObjectURL(url)); previewUrls=[];
    resetAnalysis(); el('visionThumbnails').replaceChildren();
    el('processingState').classList.remove('hidden');
    el('processingState').innerHTML='<div class="empty-visual">AI</div><p>Ảnh đã sẵn sàng. Bấm Chạy nhận diện để bắt đầu.</p>';
    el('recognitionResults').replaceChildren();
    if (!files.length) {el('visionImage').classList.add('hidden');el('visionPlaceholder').classList.remove('hidden');return;}
    text('visionSourceMeta', 'Ảnh tải lên · Chờ nhận diện');
    files.forEach((file,index)=>{
      const url=URL.createObjectURL(file);previewUrls.push(url);
      const button=document.createElement('button');button.className='vision-thumb';button.type='button';button.title=file.name;
      button.setAttribute('aria-label',`Xem ảnh ${file.name}`);button.setAttribute('aria-pressed',String(index===0));
      const img=document.createElement('img');img.src=url;img.alt=file.name;button.append(img);
      button.addEventListener('click',()=>{resetAnalysis();showImage(url,file.name);el('visionThumbnails').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===button)));});
      el('visionThumbnails').append(button);
    });
    showImage(previewUrls[0],files[0].name);text('visionStateLabel','ẢNH ĐÃ SẴN SÀNG');text('visionCaption',`${files.length} ảnh trong lượt nhận diện`);
  }
  function notice(title, description, warning=false) {
    text('analysisNoticeTitle',title);text('analysisNoticeText',description);
    document.querySelector('.analysis-notice').classList.toggle('warning-notice',warning);
  }
  function processing() {
    resetAnalysis();text('visionStateLabel','ĐANG XỬ LÝ');text('visionCaption','Đang phát hiện vùng biển số và trích xuất OCR…');
    notice('Pipeline đang xử lý','Kết quả sẽ hiển thị ngay khi hệ thống hoàn tất nhận diện.');
    text('studioActivityLabel','AI ĐANG XỬ LÝ');
  }
  function failed(message) {text('studioActivityLabel','AI SẴN SÀNG');text('visionStateLabel','XỬ LÝ CHƯA HOÀN TẤT');text('visionCaption','Hãy kiểm tra thông báo và thử lại');notice('Không thể hoàn tất nhận diện',message,true);}
  function result(item) {
    selectedResult=item; showImage(item.source_url,item.source_name);
    const plate=displayPlate(item.plate_final);
    text('visionSourceMeta', item.source_kind === 'video' ? `Video · Khung hình ${item.frame_index}` : item.source_kind === 'camera' ? 'Camera · Khung hình đã lưu' : 'Ảnh nguồn · Kết quả đã lưu');
    text('analysisPlate',plate);text('analysisRaw',item.plate_ai_raw || 'Chưa đọc được ký tự');
    text('analysisNormalized',item.plate_ai_normalized ? displayPlate(item.plate_ai_normalized) : '—');text('analysisConfidence',(Number(item.ocr_confidence)||0).toFixed(2));
    el('analysisConfidenceBar').style.width=`${Math.max(0,Math.min(100,(Number(item.ocr_confidence)||0)*100))}%`;
    confidenceGauge.style.setProperty('--ocr-score', el('analysisConfidenceBar').style.width);
    const labels={pending:'Cần hậu kiểm',confirmed:'Đã xác nhận',corrected:'Đã hiệu chỉnh',auto_accepted:'Tự xác minh',rejected:'Không hợp lệ'};
    text('analysisStatus',labels[item.review_status]||item.review_status); el('analysisStatus').className=`status-pill ${item.review_status}`;
    const classification = item.classification || {};
    text('analysisColor',`Màu biển: ${{white:'Trắng',yellow:'Vàng',blue:'Xanh',red:'Đỏ',unknown:'Chưa rõ'}[item.plate_color]||'Chưa rõ'}`);
    const learnedLayout=classification.layout_method&&classification.layout_method===classification.model_name;
    text('analysisType',`Bố cục: ${{one_line:'1 dòng',two_line:'2 dòng',unknown:'Chưa rõ'}[item.plate_type]||'Chưa rõ'}${learnedLayout?' · '+percent(classification.layout_confidence):''}`);
    text('analysisCategory', classification.category_label || 'Chưa đủ bằng chứng để phân loại');
    text('analysisTextColor', `Màu chữ: ${{white:'Trắng',black:'Đen',red_black:'Ký hiệu đỏ, số đen',unknown:'Chưa rõ'}[classification.text_color] || 'Chưa đo'}${classification.special_code ? ' · Ký hiệu ' + classification.special_code : ''}${classification.needs_review ? ' · Cần xác minh phân loại' : ''}`);
    text('analysisTiming',`Thời gian xử lý: ${Number(item.processing_ms)||0} ms`);
    text('analysisDetector',`Độ tin cậy phát hiện: ${percent(item.detector_confidence)} · ${item.detector_model||'—'}`);
    const crop=document.createElement('img');crop.src=item.crop_url;crop.alt='Ảnh cắt biển số từ kết quả AI';el('analysisCrop').replaceChildren(crop);
    const warning=item.review_status==='pending'||item.review_status==='rejected';
    notice(warning?'Kết quả cần được kiểm tra':'Kết quả đã được xác minh',warning?'Mở bằng chứng để kiểm tra biển số và xác nhận kết quả.':'Ảnh nguồn, vùng cắt và đầu ra AI được lưu cùng kết quả.',warning);
    text('visionBoxLabel',`${plate}  ${percent(item.detector_confidence)}`);text('visionStateLabel','ĐÃ XỬ LÝ');text('visionCaption',`Kết quả tốt nhất · ${Number(item.processing_ms)||0} ms`);
    el('studioDetailButton').disabled=false;positionBox();
  }
  function results(items) {
    text('studioActivityLabel','AI SẴN SÀNG');
    el('visionThumbnails').replaceChildren();
    if (!items.length) {resetAnalysis();text('visionStateLabel','KHÔNG CÓ KẾT QUẢ');text('visionCaption','Không phát hiện được kết quả nhận diện');return;}
    (items.length > 1 ? items : []).forEach((item,index)=>{
      const button=document.createElement('button');button.type='button';button.className='vision-thumb';button.setAttribute('aria-pressed',String(index===0));button.setAttribute('aria-label',`Xem kết quả ${item.plate_final||index+1}`);
      const img=document.createElement('img');img.src=item.crop_url;img.alt=item.plate_final||'Vùng phát hiện';button.append(img);
      button.addEventListener('click',()=>{result(item);el('visionThumbnails').querySelectorAll('button').forEach(x=>x.setAttribute('aria-pressed',String(x===button)));});el('visionThumbnails').append(button);
    });result(items[0]);
  }
  function positionBox() {
    const img=el('visionImage'), box=el('visionBox'),stage=el('visionStage'),bbox=selectedResult?.bbox;
    if(!bbox||!img.naturalWidth||!stage.clientWidth){box.classList.add('hidden');return;}
    const scale=Math.min(stage.clientWidth/img.naturalWidth,stage.clientHeight/img.naturalHeight);
    box.style.left=`${(stage.clientWidth-img.naturalWidth*scale)/2+bbox.x*scale}px`;
    box.style.top=`${(stage.clientHeight-img.naturalHeight*scale)/2+bbox.y*scale}px`;
    box.style.width=`${bbox.width*scale}px`;box.style.height=`${bbox.height*scale}px`;box.classList.remove('hidden');
  }
  const confidenceValue = el('analysisConfidence');
  const classificationDetails = document.createElement('p');
  classificationDetails.className = 'classification-description';
  classificationDetails.id = 'analysisCategory';
  classificationDetails.textContent = 'Chưa đủ bằng chứng để phân loại';
  const textColorDetails = document.createElement('small');
  textColorDetails.className = 'classification-evidence';
  textColorDetails.id = 'analysisTextColor';
  textColorDetails.textContent = 'Màu chữ: —';
  el('analysisType').parentElement.after(classificationDetails, textColorDetails);
  const confidenceGauge = confidenceValue.closest('.confidence-line');
  confidenceGauge.classList.add('ocr-gauge');
  confidenceGauge.firstElementChild.textContent = 'ĐIỂM OCR';
  el('visionFullscreen').addEventListener('click', async () => {
    if (document.fullscreenElement) await document.exitFullscreen();
    else await el('visionStage').requestFullscreen();
  });
  el('visionFullscreen').hidden = !document.fullscreenEnabled;
  icons();
  document.querySelectorAll('.nav').forEach(button=>{const label=button.querySelector('span').textContent;button.setAttribute('aria-label',label);button.title=label;});
  document.querySelectorAll('label[for="imageInput"]').forEach(label=>{label.tabIndex=0;label.setAttribute('role','button');label.addEventListener('keydown',event=>{if(event.key==='Enter'||event.key===' '){event.preventDefault();el('imageInput').click();}});});
  el('visionImage').addEventListener('load',positionBox);new ResizeObserver(positionBox).observe(el('visionStage'));
  function clock(){text('studioClock',new Date().toLocaleTimeString('vi-VN',{hour12:false}));}clock();setInterval(clock,1000);
  return {user,page,dashboard,cameras,files,processing,failed,results,get selectedResult(){return selectedResult;}};
})();
