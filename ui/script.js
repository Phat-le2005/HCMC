const queryInput = document.getElementById('query-input');
const queryType = document.getElementById('query-type');
const btnSearch = document.getElementById('btn-search');
const statusDiv = document.getElementById('search-status');
const resultsGrid = document.getElementById('results-grid');
const approvedListDiv = document.getElementById('approved-list');
const btnExport = document.getElementById('btn-export');
const trakeInputs = document.getElementById('trake-inputs');
const trakeEventsContainer = document.getElementById('trake-events-container');
const btnAddEvent = document.getElementById('btn-add-event');

let approvedItems = [];
let currentResults = [];

// Base API URL
const API_BASE = window.location.origin;

// Toggle TRAKE inputs
queryType.addEventListener('change', () => {
    if (queryType.value === 'TRAKE') {
        queryInput.style.display = 'none';
        trakeInputs.style.display = 'flex';
    } else {
        queryInput.style.display = 'block';
        trakeInputs.style.display = 'none';
    }
});
// Trigger once on load in case browser remembers the dropdown state
queryType.dispatchEvent(new Event('change'));

// Add more TRAKE events
btnAddEvent.addEventListener('click', () => {
    const count = trakeEventsContainer.children.length + 1;
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'glass-input trake-event-input';
    input.placeholder = `E${count}: Sự kiện ${count}...`;
    trakeEventsContainer.appendChild(input);
});

btnSearch.addEventListener('click', async () => {
    let text = "";
    if (queryType.value === 'TRAKE') {
        const inputs = Array.from(document.querySelectorAll('.trake-event-input'));
        text = inputs.map((input, idx) => {
            const val = input.value.trim();
            return val ? `E${idx+1}: ${val}` : "";
        }).filter(v => v !== "").join("\n");
    } else {
        text = queryInput.value.trim();
    }
    
    if (!text) return;

    statusDiv.textContent = 'Đang truy xuất 3 luồng giác quan (Visual, ASR, OCR)...';
    resultsGrid.innerHTML = '';
    
    // Disable button during search
    btnSearch.disabled = true;
    btnSearch.textContent = 'Đang xử lý...';

    try {
        const payload = {
            query_text: text,
            top_k: 150
        };
        
        if (queryType.value) {
            payload.query_type_hint = queryType.value;
        }

        const res = await fetch(`${API_BASE}/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        });

        if (!res.ok) {
            throw new Error(`API Error: ${res.status}`);
        }

        const data = await res.json();
        statusDiv.textContent = `Tìm thấy kết quả trong ${data.latency_ms}ms (Mode: ${data.pipeline_mode})`;
        renderResults(data);

    } catch (err) {
        statusDiv.textContent = `Lỗi: ${err.message}`;
    } finally {
        btnSearch.disabled = false;
        btnSearch.textContent = 'Truy xuất';
    }
});

function renderResults(data) {
    const results = data.results || [];
    currentResults = results;
    if (results.length === 0) {
        resultsGrid.innerHTML = '<p style="color:var(--text-secondary)">Không tìm thấy kết quả phù hợp.</p>';
        return;
    }

    results.forEach((item, index) => {
        let frameId = item.frame_id;
        if (!frameId && item.frame_ids && item.frame_ids.length > 0) {
            frameId = item.frame_ids[0];
        }
        
        // Ưu tiên dùng image_url từ API (đường dẫn ảnh thật)
        const imageUrl = item.image_url 
            ? `${API_BASE}${item.image_url}` 
            : `${API_BASE}/images/${frameId}.jpg`;
        
        // Build card HTML
        const card = document.createElement('div');
        card.className = 'result-card glass-panel';
        card.id = `card-${frameId}`;
        
        let extraInfo = '';
        let galleryHtml = '';
        const btcIndexDisplay = (item.frame_idx !== undefined) ? item.frame_idx : frameId;

        if (item.answer !== undefined) {
            if (item.answer) {
                extraInfo = `
                    <div class="vqa-answer" style="background: rgba(99, 102, 241, 0.2); border: 1px solid #6366f1; padding: 8px; border-radius: 6px; margin: 6px 0; color: #c7d2fe; font-weight: bold; font-size: 0.95em;">
                        🤖 <strong>VLM:</strong> ${item.answer}
                    </div>
                    <button class="btn-action" onclick="copySubmissionLine('${item.video_id},${btcIndexDisplay},\\"${item.answer}\\"')" style="background: #10b981; color: #fff; border: none; padding: 5px 8px; border-radius: 4px; font-size: 0.82em; cursor: pointer; width: 100%; margin-bottom: 6px;">
                        📋 Copy dòng nộp: ${item.video_id},${btcIndexDisplay},"${item.answer}"
                    </button>
                `;
            } else {
                extraInfo = `
                    <div id="vqa-box-${frameId}" style="margin: 8px 0;">
                        <button class="btn-action" id="btn-vqa-${frameId}" onclick="askVqaOnCard(${index}, '${item.video_id}', '${frameId}')" style="background: linear-gradient(135deg, #6366f1, #8b5cf6); color: #fff; font-weight: bold; border: none; padding: 7px 12px; border-radius: 6px; cursor: pointer; width: 100%; box-shadow: 0 2px 4px rgba(0,0,0,0.2);">
                            🎯 Hỏi VLM trên Video này
                        </button>
                    </div>
                `;
            }
        } else if (item.frame_ids && item.frame_ids.length > 1) {
            // Hiển thị định dạng TRAKE: VideoID, Index1, Index2, Index3...
            const displayIndices = (item.frame_indices && item.frame_indices.length > 0)
                ? item.frame_indices
                : item.frame_ids.map(f => {
                    const parts = f.split('_');
                    return parts.length > 2 ? parts[2] : f;
                });
            const trakeStr = `${item.video_id}, ${displayIndices.join(', ')}`;
            extraInfo = `<div class="card-meta" style="color: #4CAF50; font-weight: bold; font-size: 0.9em; margin-top: 5px;">📍 ${trakeStr}</div>`;
            
            // Render mini-gallery
            galleryHtml = '<div class="trake-gallery">';
            item.frame_ids.forEach((fId, i) => {
                const thumbUrl = (item.image_urls && item.image_urls[i]) 
                    ? `${API_BASE}${item.image_urls[i]}`
                    : `${API_BASE}/images/${fId}.jpg`;
                const idxLabel = (item.frame_indices && item.frame_indices[i] !== undefined) ? item.frame_indices[i] : fId;
                galleryHtml += `<img src="${thumbUrl}" class="trake-thumb" onmouseover="document.getElementById('main-img-${frameId}').src='${thumbUrl}'" title="Event ${i+1}: Index ${idxLabel}" onerror="this.style.display='none'">`;
            });
            galleryHtml += '</div>';
        }

        card.innerHTML = `
            <div class="card-img-wrapper">
                <img id="main-img-${frameId}" src="${imageUrl}" alt="Keyframe ${frameId}" class="card-img" onerror="this.src='data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxMDAlIiBoZWlnaHQ9IjEwMCUiPjxyZWN0IHdpZHRoPSIxMDAlIiBoZWlnaHQ9IjEwMCUiIGZpbGw9IiMzMzMiLz48dGV4dCB4PSI1MCUiIHk9IjUwJSIgZmlsbD0iI2ZmZiIgZHk9Ii4zZW0iIHRleHQtYW5jaG9yPSJtaWRkbGUiPkltYWdlIE5vdCBGb3VuZDwvdGV4dD48L3N2Zz4='">
            </div>
            ${galleryHtml}
            <div class="card-content">
                <div class="card-title">#${index + 1} ${item.video_id}</div>
                <div class="card-meta">BTC Index: <strong>${btcIndexDisplay}</strong> <span style="font-size:0.85em;color:var(--text-secondary)">(${frameId})</span></div>
                <div class="card-meta">Score: ${item.score ? item.score.toFixed(4) : (item.alignment_score ? item.alignment_score.toFixed(4) : 'N/A')}</div>
                ${extraInfo}
                <div class="card-actions">
                    <button class="btn-action btn-approve" onclick="approveItem(${index})">Approve</button>
                    <button class="btn-action btn-reject" onclick="rejectItem('${frameId}')">Reject</button>
                </div>
            </div>
        `;
        resultsGrid.appendChild(card);
    });
}

window.approveItem = function(index) {
    const item = currentResults[index];
    if (!item) return;
    
    let frameId = item.frame_id || (item.frame_ids && item.frame_ids[0]);
    // Check if already approved
    if (approvedItems.some(i => (i.frame_id || (i.frame_ids && i.frame_ids[0])) == frameId)) return;

    approvedItems.push(item);
    updateApprovedList();
    
    // Hide card from grid
    const card = document.getElementById(`card-${frameId}`);
    if (card) card.style.opacity = '0.3';
}

window.rejectItem = function(frameId) {
    const card = document.getElementById(`card-${frameId}`);
    if (card) {
        card.style.display = 'none';
    }
}

function updateApprovedList() {
    approvedListDiv.innerHTML = '';
    approvedItems.forEach(item => {
        let frameId = item.frame_id || (item.frame_ids && item.frame_ids[0]);
        let btcIndex = (item.frame_idx !== undefined) ? item.frame_idx : frameId;
        let displayStr = `${item.video_id}, ${btcIndex}`;
        
        if (item.answer !== undefined) {
            displayStr = `${item.video_id}, ${btcIndex} ("${item.answer}")`;
        } else if (item.frame_indices && item.frame_indices.length > 0) {
            displayStr = `${item.video_id}, ${item.frame_indices.join(', ')}`;
        } else if (item.frame_ids !== undefined) {
            const kf_indices = item.frame_ids.map(f => {
                const parts = f.split('_');
                return parts.length > 2 ? parts[2] : f;
            });
            displayStr = `${item.video_id}, ${kf_indices.join(', ')}`;
        }

        const div = document.createElement('div');
        div.className = 'approved-item';
        div.innerHTML = `
            <span>${displayStr}</span>
            <span class="remove-btn" onclick="removeApproved('${frameId}')">✕</span>
        `;
        approvedListDiv.appendChild(div);
    });
}

window.removeApproved = function(frameId) {
    approvedItems = approvedItems.filter(i => (i.frame_id || (i.frame_ids && i.frame_ids[0])) != frameId);
    updateApprovedList();
    
    const card = document.getElementById(`card-${frameId}`);
    if (card) card.style.opacity = '1';
}

// Export CSV (Định dạng nộp chuẩn BTC: video_id, index_frame, [answer])
btnExport.addEventListener('click', () => {
    if (approvedItems.length === 0) {
        alert("Chưa có kết quả nào được duyệt!");
        return;
    }
    
    let csvContent = "";
    
    const extractFrameIdx = (item) => {
        if (item && item.frame_idx !== undefined && item.frame_idx !== null) {
            return item.frame_idx;
        }
        const frameIdStr = item.frame_id || "";
        const parts = frameIdStr.split('_');
        return parts.length > 2 ? parts[2] : frameIdStr;
    };
    
    approvedItems.forEach(item => {
        if (item.answer !== undefined) {
            // Bài toán Q&A: L01_V028,3450,"Năm người" (Escaping quote theo chuẩn RFC 4180 / BTC)
            let ans = String(item.answer || "").trim().replace(/"/g, '""');
            let frameIdx = extractFrameIdx(item);
            csvContent += `${item.video_id},${frameIdx},"${ans}"\n`;
        } else if (item.frame_indices !== undefined && item.frame_indices.length > 0) {
            // Bài toán TRAKE: L10_V001,1200,1850,2100,2450 (KHÔNG CÓ KHOẢNG TRẮNG)
            csvContent += `${item.video_id},${item.frame_indices.join(',')}\n`;
        } else if (item.frame_ids !== undefined && item.frame_ids.length > 0) {
            const kf_indices = item.frame_ids.map(f => {
                const parts = f.split('_');
                return parts.length > 2 ? parts[2] : f;
            });
            csvContent += `${item.video_id},${kf_indices.join(',')}\n`;
        } else {
            // Bài toán KIS: L00_V000,1234
            let frameIdx = extractFrameIdx(item);
            csvContent += `${item.video_id},${frameIdx}\n`;
        }
    });
    
    // Tự động đặt tên file theo chuẩn bài toán
    let defaultFilename = "submission.csv";
    if (queryType.value === 'QnA') defaultFilename = "query-qa.csv";
    else if (queryType.value === 'TRAKE') defaultFilename = "query-trake.csv";
    else if (queryType.value === 'KIS') defaultFilename = "query-kis.csv";

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.setAttribute("href", url);
    link.setAttribute("download", defaultFilename);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
});

// =====================================================================
// INTERACTIVE ON-DEMAND VQA (HUMAN-IN-THE-LOOP)
// =====================================================================

window.askVqaOnCard = async function(index, videoId, frameId) {
    const btn = document.getElementById(`btn-vqa-${frameId}`);
    const vqaBox = document.getElementById(`vqa-box-${frameId}`);
    const queryText = queryInput.value.trim();
    
    if (!queryText) {
        alert("Vui lòng nhập câu hỏi trong ô tìm kiếm!");
        return;
    }
    
    if (btn) {
        btn.disabled = true;
        btn.innerHTML = '⏳ Đang đọc phông bạt & lời thoại...';
        btn.style.opacity = '0.7';
    }
    
    try {
        const response = await fetch(`${API_BASE}/qa/ask`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                query_text: queryText,
                video_id: videoId,
                frame_id: frameId
            })
        });
        
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        
        const data = await response.json();
        
        // Update current result item
        if (currentResults[index]) {
            currentResults[index].answer = data.answer;
            currentResults[index].frame_idx = data.frame_idx;
        }
        
        if (vqaBox) {
            vqaBox.innerHTML = `
                <div class="vqa-answer" style="background: rgba(99, 102, 241, 0.25); border: 1px solid #6366f1; padding: 8px; border-radius: 6px; margin: 6px 0; color: #c7d2fe; font-weight: bold; font-size: 0.95em;">
                    🤖 <strong>VLM:</strong> ${data.answer}
                </div>
                <button class="btn-action" onclick="copySubmissionLine('${data.submission_line}')" style="background: #10b981; color: #fff; border: none; padding: 5px 8px; border-radius: 4px; font-size: 0.82em; cursor: pointer; width: 100%; margin-bottom: 6px;">
                    📋 Copy dòng nộp: ${data.submission_line}
                </button>
            `;
        }
        
        // Tự động thêm vào danh sách đã duyệt
        approveItem(index);
        
    } catch (err) {
        console.error("VQA Error:", err);
        if (btn) {
            btn.disabled = false;
            btn.innerHTML = '❌ Lỗi kết nối. Thử lại';
            btn.style.opacity = '1';
        }
    }
};

window.copySubmissionLine = function(text) {
    navigator.clipboard.writeText(text).then(() => {
        alert(`Đã sao chép dòng nộp bài chuẩn BTC:\n${text}`);
    }).catch(err => {
        console.error("Copy error:", err);
        prompt("Sao chép dòng nộp bài:", text);
    });
};

