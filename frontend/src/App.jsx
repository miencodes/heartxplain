import React, { useState, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import AdvancedAnalysisPanel from './AdvancedAnalysisPanel';
import {
    Activity,
    Heart,
    Info,
    ChevronRight,
    AlertCircle,
    CheckCircle,
    Menu,
    X,
    TrendingUp,
    ShieldCheck,
    Database,
    BarChart2,
    Sparkles,
    Bot,
    FileText,
    MessageCircle,
    Send,
    Minimize2,
    Paperclip,
    Image as ImageIcon,
    Trash2,
    Shield
} from 'lucide-react';
import {
    BarChart,
    Bar,
    XAxis,
    YAxis,
    CartesianGrid,
    Tooltip,
    Legend,
    ResponsiveContainer,
    Cell
} from 'recharts';

// --- Configuration & Constants ---

// API URL - uses environment variable in production, fallback to localhost for dev
// API URL - uses environment variable in production, fallback to /api for monorepo or localhost for dev
const API_URL = import.meta.env.VITE_API_URL || (import.meta.env.PROD ? '/api' : 'http://localhost:8000');

const COLORS = {
    bg: '#F8FAFC',
    card: '#FFFFFF',
    border: '#E5EAF1',
    textPrimary: '#0F172A',
    textSecondary: '#64748B',
    primary: '#F87171',
    primaryHover: '#DC2626',
    softBlue: '#FEE2E2',
    heartRed: '#F87171',
    softRed: '#FEE2E2',
    darkRed: '#DC2626',
    success: '#22C55E',
    warning: '#FACC15',
    error: '#EF4444',
};

// Form Configuration - Clinical Cardiovascular Model
const FEATURES = [
    { name: 'age', label: 'Age (Years)', type: 'range', min: 18, max: 100, step: 1, defaultValue: 50 },
    { name: 'gender', label: 'Gender', type: 'select', options: [{ val: 'Male', label: 'Male' }, { val: 'Female', label: 'Female' }], defaultValue: 'Male' },
    { name: 'height', label: 'Height (cm)', type: 'range', min: 100, max: 250, step: 1, defaultValue: 170 },
    { name: 'weight', label: 'Weight (kg)', type: 'range', min: 30, max: 200, step: 0.5, defaultValue: 70 },
    { name: 'ap_hi', label: 'Systolic Blood Pressure (Upper)', type: 'range', min: 60, max: 240, step: 1, defaultValue: 120 },
    { name: 'ap_lo', label: 'Diastolic Blood Pressure (Lower)', type: 'range', min: 40, max: 160, step: 1, defaultValue: 80 },
    { name: 'cholesterol', label: 'Cholesterol Level', type: 'select', options: [{ val: 'Normal', label: 'Normal' }, { val: 'Above Normal', label: 'Above Normal' }, { val: 'Well Above Normal', label: 'Well Above Normal' }], defaultValue: 'Normal' },
    { name: 'gluc', label: 'Glucose Level', type: 'select', options: [{ val: 'Normal', label: 'Normal' }, { val: 'Above Normal', label: 'Above Normal' }, { val: 'Well Above Normal', label: 'Well Above Normal' }], defaultValue: 'Normal' },
    { name: 'smoke', label: 'Do you smoke?', type: 'select', options: [{ val: 'Yes', label: 'Yes' }, { val: 'No', label: 'No' }], defaultValue: 'No' },
    { name: 'alco', label: 'Do you drink alcohol?', type: 'select', options: [{ val: 'Yes', label: 'Yes' }, { val: 'No', label: 'No' }], defaultValue: 'No' },
    { name: 'active', label: 'Regular Physical Activity?', type: 'select', options: [{ val: 'Yes', label: 'Yes' }, { val: 'No', label: 'No' }], defaultValue: 'Yes' },
];

// Human-readable labels
const FEATURE_LABELS = {
    age: 'Age',
    gender: 'Gender',
    height: 'Height',
    weight: 'Weight',
    ap_hi: 'Systolic BP',
    ap_lo: 'Diastolic BP',
    cholesterol: 'Cholesterol',
    gluc: 'Glucose',
    smoke: 'Smoking',
    alco: 'Alcohol',
    active: 'Exercise',
    bmi: 'BMI',
    pulse_pressure: 'Pulse Pressure',
    map: 'Mean Arterial Pressure'
};

// Plain English explanations
const FACTOR_DESCRIPTIONS = {
    age: { good: 'Younger age group', bad: 'Age is a natural risk factor' },
    gender: { good: 'Gender-related risk is lower', bad: 'Gender-related risk factor' },
    height: { good: 'Proportionate metrics', bad: 'Height/Weight proportion affects heart' },
    weight: { good: 'Healthy weight management', bad: 'Weight may place strain on the heart' },
    ap_hi: { good: 'Healthy systolic pressure', bad: 'Elevated systolic blood pressure' },
    ap_lo: { good: 'Healthy diastolic pressure', bad: 'Elevated diastolic blood pressure' },
    cholesterol: { good: 'Normal cholesterol ranges', bad: 'Elevated cholesterol' },
    gluc: { good: 'Normal glucose ranges', bad: 'Elevated glucose levels' },
    smoke: { good: 'Non-smoker status is protective', bad: 'Smoking damages cardiovascular walls' },
    alco: { good: 'No heavy drinking', bad: 'Alcohol consumption affects heart rhythm' },
    active: { good: 'Regular exercise strengthens heart', bad: 'Sedentary state weakens circulation' },
    bmi: { good: 'BMI in healthy range', bad: 'Body mass poses cardiovascular strain' },
    pulse_pressure: { good: 'Arterial stiffness is low', bad: 'Wide pulse pressure indicates stiff arteries' },
    map: { good: 'Healthy organ perfusion pressure', bad: 'Abnormal mean arterial pressure' }
};

// --- Gemini API Logic (Predictor) ---
// --- Gemini API Logic (Predictor) ---
const callGeminiAPI = async (formData, resultData) => {
    try {
        const response = await fetch(`${API_URL}/generate-health-insights`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({
                formData: formData,
                resultData: resultData
            })
        });

        if (!response.ok) throw new Error('Backend Insight API failed');
        const data = await response.json();
        return data.insight || "Could not generate insights.";
    } catch (error) {
        console.error(error);
        return "Sorry, our AI consultant is currently unavailable. Please try again later.";
    }
};

// --- Gemini API Logic (Chatbot) ---
// --- Gemini API Logic (Chatbot) ---
const callGeminiChat = async (history, newMessage, imageBase64 = null) => {
    try {
        const response = await fetch(`${API_URL}/chat`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                history: history,
                message: newMessage,
                image: imageBase64
            })
        });
        if (!response.ok) throw new Error('Backend Chat API failed');
        const data = await response.json();
        return data.reply || "I'm having trouble thinking right now.";
    } catch (error) {
        console.error(error);
        return "I'm currently offline. Please check your connection.";
    }
};


// --- Components ---

const Sidebar = ({ activePage, setActivePage, isOpen, toggleSidebar }) => {
    const menuItems = [
        { id: 'home', label: 'Home', icon: HomeIcon },
        { id: 'predictor', label: 'Predictor', icon: Activity },
        { id: 'about', label: 'About', icon: Info },
    ];

    return (
        <>
            {/* Sidebar Backdrop for Mobile */}
            {isOpen && (
                <div
                    className="fixed inset-0 bg-black/20 z-30 lg:hidden backdrop-blur-sm"
                    onClick={toggleSidebar}
                />
            )}

            <aside
                className={`fixed left-0 top-0 h-full z-40 bg-white border-r border-[#E5EAF1] w-64 shadow-lg flex flex-col justify-between transition-transform duration-300 ease-in-out lg:translate-x-0
                    ${isOpen ? 'translate-x-0' : '-translate-x-full'}
                `}
            >
                <div>
                    <div className="p-4 flex flex-col items-center border-b border-slate-100 relative">
                        <img src="/logoXplain.png" alt="HeartXplain" className="w-40 h-auto" />
                        {/* Mobile Close Button */}
                        <button onClick={toggleSidebar} className="lg:hidden absolute top-4 right-4 p-1 text-slate-400 hover:text-red-500">
                            <X className="w-5 h-5" />
                        </button>
                    </div>

                    <nav className="p-4 space-y-2">
                        {menuItems.map((item) => {
                            const Icon = item.icon;
                            const isActive = activePage === item.id;
                            return (
                                <button
                                    key={item.id}
                                    onClick={() => {
                                        setActivePage(item.id);
                                        // Close sidebar on mobile when item clicked
                                        if (window.innerWidth < 1024) toggleSidebar();
                                    }}
                                    className={`w-full flex items-center gap-3 px-4 py-3 rounded-xl transition-all duration-200 font-medium
                  ${isActive
                                            ? 'bg-[#FEE2E2] text-[#DC2626] shadow-sm'
                                            : 'text-slate-500 hover:bg-slate-50 hover:text-slate-900'
                                        }
                `}
                                >
                                    <Icon className={`w-5 h-5 ${isActive ? 'stroke-2' : 'stroke-[1.5]'}`} />
                                    {item.label}
                                </button>
                            );
                        })}
                    </nav>
                </div>
            </aside>
        </>
    );
};

const Chatbot = () => {
    const [isOpen, setIsOpen] = useState(false);
    const [messages, setMessages] = useState([
        { role: 'ai', text: 'Hi! 👋 I\'m here to help. Ask me anything about HeartXplain or heart health!' }
    ]);
    const [input, setInput] = useState("");
    const [isTyping, setIsTyping] = useState(false);
    const [selectedImage, setSelectedImage] = useState(null);
    const [imagePreview, setImagePreview] = useState(null);
    const messagesEndRef = useRef(null);
    const fileInputRef = useRef(null);

    // Scroll to bottom whenever messages change or window opens
    const scrollToBottom = () => {
        if (messagesEndRef.current) {
            messagesEndRef.current.scrollIntoView({ behavior: "smooth" });
        }
    };

    // Use a layout effect to ensure scrolling happens after DOM updates
    React.useLayoutEffect(() => {
        if (isOpen) {
            // Small timeout to ensure the browser has calculated the new layout
            const timeoutId = setTimeout(scrollToBottom, 100);
            return () => clearTimeout(timeoutId);
        }
    }, [messages, isOpen, imagePreview]);

    // Body Scroll Locking: Prevent background scroll when chat is open
    useEffect(() => {
        if (isOpen) {
            // Save original styles
            const originalOverflow = document.body.style.overflow;
            const originalPaddingRight = document.body.style.paddingRight;
            
            // Calculate scrollbar width to prevent layout shift
            const scrollbarWidth = window.innerWidth - document.documentElement.clientWidth;
            
            document.body.style.overflow = 'hidden';
            if (scrollbarWidth > 0) {
                document.body.style.paddingRight = `${scrollbarWidth}px`;
            }

            return () => {
                document.body.style.overflow = originalOverflow;
                document.body.style.paddingRight = originalPaddingRight;
            };
        }
    }, [isOpen]);

    const handleFileSelect = (e) => {
        const file = e.target.files[0];
        if (file) {
            setSelectedImage(file);
            const reader = new FileReader();
            reader.onloadend = () => {
                setImagePreview(reader.result);
            };
            reader.readAsDataURL(file);
        }
    };

    const removeImage = () => {
        setSelectedImage(null);
        setImagePreview(null);
        if (fileInputRef.current) fileInputRef.current.value = "";
    };

    const handleSend = async (e) => {
        e.preventDefault();
        if (!input.trim() && !selectedImage) return;

        let imageBase64 = null;
        if (selectedImage) {
            imageBase64 = imagePreview;
        }

        const userMsg = { role: 'user', text: input, image: imageBase64 };
        setMessages(prev => [...prev, userMsg]);

        setInput("");
        removeImage();
        setIsTyping(true);

        const currentHistory = [...messages, userMsg];
        const replyText = await callGeminiChat(currentHistory, input, imageBase64);

        setMessages([...currentHistory, { role: 'ai', text: replyText }]);
        setIsTyping(false);
    };

    return (
        <>
            <AnimatePresence>
                {isOpen && (
                    <motion.div
                        initial={{ opacity: 0, y: '100%' }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: '100%' }}
                        transition={{ type: "spring", damping: 25, stiffness: 200 }}
                        // h-[100dvh] ensures it fills the dynamic viewport accurately on mobile
                        className="fixed inset-0 z-[60] bg-white flex flex-col overflow-hidden h-[100dvh]"
                    >
                        {/* Header */}
                        <div className="bg-[#F87171] p-4 flex justify-between items-center text-white shrink-0 shadow-sm">
                            <div className="flex items-center gap-2">
                                <Bot className="w-6 h-6" />
                                <span className="font-bold text-lg">HeartXplain Assistant</span>
                            </div>
                            <button onClick={() => setIsOpen(false)} className="hover:bg-white/20 p-2 rounded-full transition-colors">
                                <Minimize2 className="w-6 h-6" />
                            </button>
                        </div>

                        {/* Messages Container */}
                        <div className="flex-1 overflow-y-auto p-4 bg-slate-50 relative custom-scrollbar">
                            <div className="max-w-3xl mx-auto w-full space-y-4 pb-4">
                                {messages.map((msg, idx) => (
                                    <div key={idx} className={`flex flex-col ${msg.role === 'user' ? 'items-end' : 'items-start'}`}>
                                        <div
                                            className={`max-w-[85%] sm:max-w-md p-4 rounded-2xl text-base ${msg.role === 'user'
                                                ? 'bg-[#F87171] text-white rounded-tr-none'
                                                : 'bg-white border border-slate-200 text-slate-700 rounded-tl-none shadow-sm'
                                                }`}
                                        >
                                            {msg.image && (
                                                <div className="mb-3 rounded-lg overflow-hidden border border-white/20">
                                                    <img src={msg.image} alt="User upload" className="w-full h-auto max-h-60 object-cover" />
                                                </div>
                                            )}
                                            {msg.text}
                                        </div>
                                    </div>
                                ))}
                                {isTyping && (
                                    <div className="flex justify-start">
                                        <div className="bg-white border border-slate-200 p-4 rounded-2xl rounded-tl-none shadow-sm flex gap-1">
                                            <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce"></span>
                                            <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce delay-75"></span>
                                            <span className="w-2 h-2 bg-slate-400 rounded-full animate-bounce delay-150"></span>
                                        </div>
                                    </div>
                                )}
                                <div ref={messagesEndRef} />
                            </div>
                        </div>

                        {/* Input Area */}
                        <div className="bg-white border-t border-slate-100 p-4 shrink-0 pb-safe">
                            <div className="max-w-3xl mx-auto">
                                {/* Image Preview */}
                                <AnimatePresence>
                                    {imagePreview && (
                                        <motion.div
                                            initial={{ opacity: 0, y: 10 }}
                                            animate={{ opacity: 1, y: 0 }}
                                            exit={{ opacity: 0, scale: 0.9 }}
                                            className="mb-3 relative inline-block"
                                        >
                                            <div className="relative rounded-xl overflow-hidden border border-slate-200 shadow-sm w-24 h-24 group">
                                                <img src={imagePreview} alt="Preview" className="w-full h-full object-cover" />
                                                <button
                                                    onClick={removeImage}
                                                    className="absolute top-1 right-1 bg-black/50 text-white p-1 rounded-full hover:bg-red-500 transition-colors"
                                                >
                                                    <Trash2 className="w-3 h-3" />
                                                </button>
                                            </div>
                                        </motion.div>
                                    )}
                                </AnimatePresence>

                                <form onSubmit={handleSend} className="flex gap-3 items-end">
                                    {/* File Input */}
                                    <input
                                        type="file"
                                        accept="image/*"
                                        ref={fileInputRef}
                                        className="hidden"
                                        onChange={handleFileSelect}
                                    />
                                    <button
                                        type="button"
                                        onClick={() => fileInputRef.current?.click()}
                                        className="bg-slate-100 hover:bg-slate-200 text-slate-500 p-4 rounded-2xl transition-colors"
                                        title="Attach image"
                                    >
                                        <Paperclip className="w-6 h-6" />
                                    </button>

                                    <input
                                        type="text"
                                        value={input}
                                        onChange={(e) => setInput(e.target.value)}
                                        placeholder={selectedImage ? "Add a caption..." : "Type a message..."}
                                        className="flex-1 bg-slate-100 border-none rounded-2xl px-6 py-4 text-base focus:ring-2 focus:ring-[#F87171] outline-none transition-all font-['Poppins']"
                                    />
                                    <button
                                        type="submit"
                                        disabled={(!input.trim() && !selectedImage) || isTyping}
                                        className="bg-[#F87171] text-white p-4 rounded-2xl hover:bg-[#DC2626] disabled:opacity-50 transition-colors shadow-lg shadow-red-100"
                                    >
                                        <Send className="w-6 h-6" />
                                    </button>
                                </form>
                            </div>
                        </div>
                    </motion.div>
                )}
            </AnimatePresence>

            <div className="fixed bottom-6 right-6 z-50">
                <motion.button
                    whileHover={{ scale: 1.1 }}
                    whileTap={{ scale: 0.9 }}
                    onClick={() => setIsOpen(!isOpen)}
                    className="bg-[#F87171] hover:bg-[#DC2626] text-white p-4 rounded-full shadow-lg shadow-red-200 transition-colors flex items-center justify-center"
                >
                    {isOpen ? <X className="w-6 h-6" /> : <MessageCircle className="w-6 h-6" />}
                </motion.button>
            </div>
        </>
    );
};

const HeroCard = ({ title, value, sub, icon: Icon, color }) => (
    <motion.div
        whileHover={{ y: -5 }}
        className="bg-white p-6 rounded-2xl border border-slate-100 shadow-sm flex flex-col justify-between h-40"
    >
        <div className="flex justify-between items-start">
            <div className={`p-3 rounded-lg ${color}`}>
                <Icon className="w-6 h-6" />
            </div>
        </div>
        <div>
            <h3 className="text-3xl font-bold text-slate-900 mb-1">{value}</h3>
            <p className="text-sm text-slate-500 font-medium">{title}</p>
            {sub && <p className="text-xs text-slate-400 mt-1">{sub}</p>}
        </div>
    </motion.div>
);

// Home Page Component
const HomePage = ({ onNavigate }) => (
    <div className="max-w-6xl mx-auto pt-8">
        <div className="flex flex-col lg:flex-row items-center gap-8 lg:gap-12 mb-16">

            {/* Hero Section - Transformed into a Centered Card */}
            <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                className="flex-1 bg-white p-8 lg:p-12 rounded-3xl border border-slate-100 shadow-xl flex flex-col items-center text-center space-y-8"
            >
                <motion.div
                    initial={{ opacity: 0, scale: 0.8 }}
                    animate={{ opacity: 1, scale: 1 }}
                    transition={{ delay: 0.1 }}
                    className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-[#FEE2E2] text-[#F87171] text-sm font-semibold"
                >
                    <span className="relative flex h-2 w-2">
                        <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#F87171] opacity-75"></span>
                        <span className="relative inline-flex rounded-full h-2 w-2 bg-[#F87171]"></span>
                    </span>
                    AI-Powered Diagnosis
                </motion.div>

                <motion.h1
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.2 }}
                    className="text-4xl lg:text-6xl font-bold text-slate-900 leading-tight"
                >
                    Heart Disease Prediction with <span className="text-[#F87171]">Transparent AI</span>
                </motion.h1>

                <motion.p
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.3 }}
                    className="text-lg text-slate-600 max-w-xl leading-relaxed"
                >
                    Heart Disease Risk Prediction with Transparent Explanations using SHAP and LIME.
                    Understand the "Why" behind the diagnosis.
                </motion.p>

                <motion.button
                    initial={{ opacity: 0, y: 20 }}
                    animate={{ opacity: 1, y: 0 }}
                    transition={{ delay: 0.4 }}
                    whileHover={{ scale: 1.05 }}
                    whileTap={{ scale: 0.95 }}
                    onClick={onNavigate}
                    className="flex items-center gap-2 bg-[#F87171] hover:bg-[#DC2626] text-white px-8 py-4 rounded-xl font-semibold shadow-lg shadow-red-200 transition-all"
                >
                    Start Prediction
                    <ChevronRight className="w-5 h-5" />
                </motion.button>
            </motion.div>

            <motion.div
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: 0.2 }}
                className="flex-1 grid grid-cols-1 sm:grid-cols-2 gap-4 w-full"
            >
                <HeroCard
                    title="Model Accuracy"
                    value="91%"
                    sub="XGBoost Algorithm"
                    icon={ShieldCheck}
                    color="bg-green-100 text-green-600"
                />
                <HeroCard
                    title="Clinician Trust"
                    value="4.0+/5"
                    sub="Verified by Experts"
                    icon={Heart}
                    color="bg-red-100 text-red-600"
                />
                <HeroCard
                    title="Health Indicators"
                    value="17"
                    sub="CDC Health Survey Metrics"
                    icon={Database}
                    color="bg-[#FEE2E2] text-[#F87171]"
                />
                <div className="bg-[#F87171] p-6 rounded-2xl shadow-lg flex flex-col justify-center items-center text-center">
                    <Activity className="text-white w-10 h-10 mb-2 opacity-80" />
                    <h3 className="text-white font-bold text-xl">Real-time Analysis</h3>
                    <p className="text-white/90 text-xs mt-2">Instant processing via API</p>
                </div>
            </motion.div>
        </div>
    </div>
);


// --- Gauge Chart Component ---
const GaugeChart = ({ percentage }) => {
    // Clamp percentage between 0 and 100
    const pct = Math.max(0, Math.min(100, percentage));
    // Angle: 0% = -90deg (left), 100% = 90deg (right)
    const angle = -90 + (pct / 100) * 180;

    // Determine risk level
    const getRiskLevel = (p) => {
        if (p < 30) return { label: 'Low Risk', color: '#22C55E' };
        if (p < 60) return { label: 'Moderate Risk', color: '#FACC15' };
        return { label: 'High Risk', color: '#EF4444' };
    };
    const risk = getRiskLevel(pct);

    return (
        <div className="flex flex-col items-center">
            <svg viewBox="0 0 200 120" className="w-64 h-40">
                {/* Background arc segments - using butt linecap for squared ends */}
                {/* Green zone 0-30% */}
                <path
                    d="M 20 100 A 80 80 0 0 1 56 34"
                    fill="none"
                    stroke="#22C55E"
                    strokeWidth="20"
                    strokeLinecap="butt"
                />
                {/* Yellow zone 30-60% */}
                <path
                    d="M 58 32 A 80 80 0 0 1 142 32"
                    fill="none"
                    stroke="#FACC15"
                    strokeWidth="20"
                    strokeLinecap="butt"
                />
                {/* Red zone 60-100% */}
                <path
                    d="M 144 34 A 80 80 0 0 1 180 100"
                    fill="none"
                    stroke="#EF4444"
                    strokeWidth="20"
                    strokeLinecap="butt"
                />
                {/* Needle */}
                <g transform={`rotate(${angle}, 100, 100)`}>
                    <line x1="100" y1="100" x2="100" y2="35" stroke="#1E293B" strokeWidth="3" strokeLinecap="round" />
                    <circle cx="100" cy="100" r="8" fill="#1E293B" />
                </g>
                {/* Labels */}
                <text x="15" y="115" fontSize="10" fill="#64748B">0%</text>
                <text x="90" y="45" fontSize="10" fill="#64748B">50%</text>
                <text x="172" y="115" fontSize="10" fill="#64748B">100%</text>
            </svg>
            <div className="text-center -mt-2">
                <span className="text-4xl font-bold" style={{ color: risk.color }}>{pct.toFixed(2)}%</span>
                <p className="text-lg font-semibold text-slate-600 mt-1">{risk.label}</p>
            </div>
        </div>
    );
};

// --- Simple Results View (Gauge + Cards) ---
const SimpleResultsView = ({ result }) => {
    if (!result || !result.lime_explanation) return null;

    // Separate protective (negative LIME values) and risk factors (positive LIME values)
    const protective = result.lime_explanation
        .filter(item => item.value < 0)
        .sort((a, b) => a.value - b.value) // Most protective first
        .slice(0, 3);

    const risky = result.lime_explanation
        .filter(item => item.value > 0)
        .sort((a, b) => b.value - a.value) // Most risky first
        .slice(0, 3);

    // Smart feature name humanizer - converts technical LIME features to natural language
    const humanizeFeature = (featureStr, isGood) => {
        const str = featureStr.toLowerCase();

        // Handle numeric comparison patterns (e.g., "0.00 < ap_hi <= 120.00")
        const extractBaseName = (s) => {
            let clean = s.replace(/[<>=!]+\s*[\d.]+/g, '').trim();
            const parts = clean.split('_');
            if (parts.length > 2) return clean; // something complex
            return clean;
        };

        const baseNameRaw = extractBaseName(featureStr);
        
        // Match against our configs
        const key = Object.keys(FACTOR_DESCRIPTIONS).find(k =>
            k.toLowerCase() === baseNameRaw.toLowerCase() ||
            baseNameRaw.toLowerCase().includes(k.toLowerCase())
        );

        if (key && FACTOR_DESCRIPTIONS[key]) {
            return isGood ? FACTOR_DESCRIPTIONS[key].good : FACTOR_DESCRIPTIONS[key].bad;
        }

        const labelKey = Object.keys(FEATURE_LABELS).find(k =>
            k.toLowerCase() === baseNameRaw.toLowerCase() ||
            str.includes(k.toLowerCase())
        );

        if (labelKey && FACTOR_DESCRIPTIONS[labelKey]) {
            return isGood ? FACTOR_DESCRIPTIONS[labelKey].good : FACTOR_DESCRIPTIONS[labelKey].bad;
        }

        const humanName = FEATURE_LABELS[labelKey] || baseNameRaw.replace(/_/g, ' ').replace(/([A-Z])/g, ' $1').trim() || "Health Metric";

        return isGood
            ? `${humanName} is working in your favor`
            : `${humanName} may need some attention`;
    };

    const getDescription = (featureStr, isGood) => {
        return humanizeFeature(featureStr, isGood);
    };

    return (
        <div className="space-y-6">
            {/* Gauge */}
            <div className="flex justify-center py-4">
                <GaugeChart percentage={result.probability} />
            </div>

            {/* Factor Cards */}
            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                {/* Protective Factors */}
                <div>
                    <h4 className="text-sm font-bold text-green-700 uppercase tracking-wide mb-3 flex items-center gap-2">
                        <CheckCircle className="w-4 h-4" /> What's Helping You
                    </h4>
                    <div className="space-y-2">
                        {protective.length > 0 ? protective.map((item, idx) => (
                            <div key={idx} className="bg-green-50 border-l-4 border-green-500 p-3 rounded-xl flex items-center gap-3">
                                <Heart className="w-5 h-5 text-green-600 flex-shrink-0" />
                                <span className="text-sm text-green-800">{getDescription(item.feature, true)}</span>
                            </div>
                        )) : (
                            <p className="text-sm text-slate-400 italic">No significant protective factors identified.</p>
                        )}
                    </div>
                </div>

                {/* Risk Factors */}
                <div>
                    <h4 className="text-sm font-bold text-red-700 uppercase tracking-wide mb-3 flex items-center gap-2">
                        <AlertCircle className="w-4 h-4" /> Areas to Watch
                    </h4>
                    <div className="space-y-2">
                        {risky.length > 0 ? risky.map((item, idx) => (
                            <div key={idx} className="bg-red-50 border-l-4 border-red-500 p-3 rounded-xl flex items-center gap-3">
                                <AlertCircle className="w-5 h-5 text-red-600 flex-shrink-0" />
                                <span className="text-sm text-red-800">{getDescription(item.feature, false)}</span>
                            </div>
                        )) : (
                            <p className="text-sm text-slate-400 italic">No significant risk factors identified.</p>
                        )}
                    </div>
                </div>
            </div>
        </div>
    );
};

// Predictor Page Component
const PredictorPage = () => {
    const [formData, setFormData] = useState({});
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState(null);
    const [aiInsight, setAiInsight] = useState(null);
    const [loadingInsight, setLoadingInsight] = useState(false);
    const [advancedView, setAdvancedView] = useState(false);

    // Advanced Analysis State
    const [uqResult, setUqResult] = useState(null);
    const [fairnessResult, setFairnessResult] = useState(null);
    const [xaiEvalResult, setXaiEvalResult] = useState(null);
    const [loadingAdvanced, setLoadingAdvanced] = useState(false);
    const [beeswarmData, setBeeswarmData] = useState(null);
    const [loadingBeeswarm, setLoadingBeeswarm] = useState(false);

    // Initialize from sessionStorage or defaults
    useEffect(() => {
        const savedData = sessionStorage.getItem('heartFormData');
        const savedResult = sessionStorage.getItem('heartPredictionResult');
        const savedUq = sessionStorage.getItem('heartUqResult');
        const savedFairness = sessionStorage.getItem('heartFairnessResult');
        const savedXaiEval = sessionStorage.getItem('heartXaiEvalResult');

        if (savedData) {
            setFormData(JSON.parse(savedData));
        } else {
            const defaults = {};
            FEATURES.forEach(f => defaults[f.name] = f.defaultValue);
            setFormData(defaults);
        }

        if (savedResult) setResult(JSON.parse(savedResult));
        if (savedUq) setUqResult(JSON.parse(savedUq));
        if (savedFairness) setFairnessResult(JSON.parse(savedFairness));
        if (savedXaiEval) setXaiEvalResult(JSON.parse(savedXaiEval));
    }, []);

    // Fetch beeswarm data when Advanced View is enabled
    useEffect(() => {
        if (advancedView && !beeswarmData && !loadingBeeswarm) {
            setLoadingBeeswarm(true);
            fetch(`${API_URL}/shap-summary`)
                .then(res => res.json())
                .then(data => {
                    setBeeswarmData(data);
                    setLoadingBeeswarm(false);
                })
                .catch(err => {
                    console.error('Beeswarm fetch error:', err);
                    setLoadingBeeswarm(false);
                });
        }
    }, [advancedView, beeswarmData, loadingBeeswarm]);

    const handleChange = (e) => {
        const { name, value } = e.target;
        // Find the feature config to determine if it's a range (numeric) or select (can be string)
        const feature = FEATURES.find(f => f.name === name);
        const isNumeric = feature?.type === 'range';
        const newData = { ...formData, [name]: isNumeric ? parseFloat(value) : value };
        setFormData(newData);
        sessionStorage.setItem('heartFormData', JSON.stringify(newData));
    };

    const handleSubmit = async (e) => {
        e.preventDefault();
        setLoading(true);
        setResult(null);
        setAiInsight(null);
        // Clear advanced results when starting new prediction
        setUqResult(null);
        setFairnessResult(null);
        setXaiEvalResult(null);
        sessionStorage.removeItem('heartUqResult');
        sessionStorage.removeItem('heartFairnessResult');
        sessionStorage.removeItem('heartXaiEvalResult');

        try {
            const response = await fetch(`${API_URL}/predict`, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify(formData),
            });

            if (!response.ok) {
                const errorData = await response.json().catch(() => ({}));
                throw new Error(errorData.detail || 'Prediction failed');
            }

            const data = await response.json();

            // Transform data for frontend
            const shapFormatted = data.shap_explanation.values.map((val, idx) => ({
                name: data.shap_explanation.feature_names[idx],
                value: val
            }));

            const limeFormatted = data.lime_explanation.map(item => ({
                feature: item.feature,
                value: item.weight,
                description: item.feature
            }));

            const finalResult = {
                prediction: data.prediction,
                probability: data.probability_percent,
                label: data.label,
                lime_explanation: limeFormatted,
                shap_values: shapFormatted
            };

            setResult(finalResult);
            sessionStorage.setItem('heartPredictionResult', JSON.stringify(finalResult));
        } catch (error) {
            console.error("Prediction failed", error);
            alert(`Prediction failed: ${error.message}. Ensure backend is running.`);
        } finally {
            setLoading(false);
        }
    };

    const handleGenerateInsight = async () => {
        if (!result) return;
        setLoadingInsight(true);
        const insight = await callGeminiAPI(formData, result);
        setAiInsight(insight);
        setLoadingInsight(false);
    };

    const resetForm = () => {
        setResult(null);
        setAiInsight(null);
        setUqResult(null);
        setFairnessResult(null);
        setXaiEvalResult(null);
        sessionStorage.removeItem('heartPredictionResult');
        sessionStorage.removeItem('heartUqResult');
        sessionStorage.removeItem('heartFairnessResult');
        sessionStorage.removeItem('heartXaiEvalResult');
    };

    // Advanced Analysis Handler
    const handleAdvancedAnalysis = async () => {
        if (!result || !formData) return;
        setLoadingAdvanced(true);

        try {
            const [uqRes, fairnessRes, xaiRes] = await Promise.all([
                fetch(`${API_URL}/uq`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                }).then(r => r.json()),
                fetch(`${API_URL}/fairness`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                }).then(r => r.json()),
                fetch(`${API_URL}/xai-eval`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(formData)
                }).then(r => r.json())
            ]);

            setUqResult(uqRes);
            setFairnessResult(fairnessRes);
            setXaiEvalResult(xaiRes);

            sessionStorage.setItem('heartUqResult', JSON.stringify(uqRes));
            sessionStorage.setItem('heartFairnessResult', JSON.stringify(fairnessRes));
            sessionStorage.setItem('heartXaiEvalResult', JSON.stringify(xaiRes));
        } catch (error) {
            console.error('Advanced analysis failed:', error);
            alert(`Advanced analysis failed: ${error.message}. Ensure the backend is running and reachable.`);
        } finally {
            setLoadingAdvanced(false);
        }
    };

    return (
        <div className="max-w-4xl mx-auto space-y-8 pb-12">
            <div className="flex justify-between items-end">
                <div>
                    <h2 className="text-3xl font-bold text-slate-900">Health Predictor</h2>
                    <p className="text-slate-500">Enter clinical parameters to assess heart disease risk.</p>
                </div>
                {result && (
                    <button onClick={resetForm} className="text-sm text-[#F87171] font-medium hover:underline">
                        Reset Prediction
                    </button>
                )}
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-12 gap-8">
                {/* Input Form */}
                <motion.div
                    layout
                    className={`bg-white rounded-2xl shadow-sm border border-slate-200 p-8 transition-all duration-500
                        ${result ? 'lg:col-span-5' : 'lg:col-span-12'}
                    `}
                >
                    <form onSubmit={handleSubmit} className="space-y-6">
                        {/* Updated Layout without Loop */}

                        {/* Render Function Reuse */}
                        {(() => {
                            const renderField = (fieldName) => {
                                const feature = FEATURES.find(f => f.name === fieldName);
                                if (!feature) return null;

                                return (
                                    <div key={feature.name} className="space-y-2 h-full flex flex-col justify-end">
                                        <label className="text-xs font-bold text-slate-700 uppercase tracking-wide flex justify-between mb-1">
                                            {feature.label}
                                            {feature.type === 'range' && (
                                                <span className="text-[#F87171] font-bold">{formData[feature.name]}</span>
                                            )}
                                        </label>

                                        {feature.type === 'select' ? (
                                            <div className="relative">
                                                <select
                                                    name={feature.name}
                                                    value={formData[feature.name] ?? ''}
                                                    onChange={handleChange}
                                                    className="w-full appearance-none bg-slate-100 border border-transparent text-slate-900 text-sm rounded-xl focus:bg-white focus:ring-2 focus:ring-[#F87171] focus:border-transparent block p-4 pr-8 transition-all font-medium"
                                                >
                                                    {feature.options.map(opt => (
                                                        <option key={opt.val} value={opt.val}>{opt.label}</option>
                                                    ))}
                                                </select>
                                                <div className="pointer-events-none absolute inset-y-0 right-0 flex items-center px-4 text-slate-500">
                                                    <svg className="fill-current h-4 w-4" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 20 20"><path d="M9.293 12.95l.707.707L15.657 8l-1.414-1.414L10 10.828 5.757 6.586 4.343 8z" /></svg>
                                                </div>
                                            </div>
                                        ) : (
                                            <div className="bg-transparent pt-2">
                                                <input
                                                    type={feature.type}
                                                    name={feature.name}
                                                    min={feature.min}
                                                    max={feature.max}
                                                    step={feature.step || 1}
                                                    value={formData[feature.name] || feature.min}
                                                    onChange={handleChange}
                                                    className={`w-full h-2 bg-slate-200 rounded-lg appearance-none cursor-pointer accent-[#F87171]`}
                                                />
                                            </div>
                                        )}
                                    </div>
                                );
                            };

                            return (
                                <div className="grid grid-cols-12 gap-x-6 gap-y-8">
                                    {/* Clinical Demographics & Body Metrics */}
                                    <div className="col-span-12 md:col-span-6">{renderField('age')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('gender')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('height')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('weight')}</div>

                                    {/* Clinical Telemetry */}
                                    <div className="col-span-12 md:col-span-6">{renderField('ap_hi')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('ap_lo')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('cholesterol')}</div>
                                    <div className="col-span-12 md:col-span-6">{renderField('gluc')}</div>

                                    {/* Lifestyle & Habits */}
                                    <div className="col-span-12 md:col-span-4">{renderField('smoke')}</div>
                                    <div className="col-span-12 md:col-span-4">{renderField('alco')}</div>
                                    <div className="col-span-12 md:col-span-4">{renderField('active')}</div>
                                </div>
                            );
                        })()}

                        <div className="pt-4">
                            <button
                                type="submit"
                                disabled={loading}
                                className={`w-full py-4 rounded-xl font-bold text-white text-lg tracking-wide transition-all flex justify-center items-center gap-2 mt-4
                  ${loading ? 'bg-slate-400 cursor-not-allowed' : 'bg-[#F87171] hover:bg-[#DC2626] shadow-xl shadow-red-200 hover:shadow-2xl hover:shadow-red-300 hover:-translate-y-1'}
                `}
                            >
                                {loading ? (
                                    <>
                                        <svg className="animate-spin h-5 w-5 text-white" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>
                                        </svg>
                                        Processing...
                                    </>
                                ) : (
                                    'Analyze Clinical Data'
                                )}
                            </button>
                        </div>
                    </form>
                </motion.div>

                {/* Results Panel */}
                <AnimatePresence>
                    {result && (
                        <motion.div
                            initial={{ opacity: 0, x: 50 }}
                            animate={{ opacity: 1, x: 0 }}
                            exit={{ opacity: 0, scale: 0.95 }}
                            className="lg:col-span-7 space-y-6"
                        >
                            {/* Results Card with Toggle */}
                            <div className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden">
                                {/* Header with Toggle */}
                                <div className="flex items-center justify-between p-6 border-b border-slate-100">
                                    <h3 className="text-xl font-bold text-slate-800">Your Results</h3>
                                    <div className="flex items-center gap-3">
                                        <span className="text-sm text-slate-500">Advanced View</span>
                                        <button
                                            onClick={() => setAdvancedView(!advancedView)}
                                            className={`relative w-12 h-6 rounded-full transition-colors ${advancedView ? 'bg-[#F87171]' : 'bg-slate-300'}`}
                                        >
                                            <span
                                                className={`absolute top-1 left-1 w-4 h-4 bg-white rounded-full shadow transition-transform ${advancedView ? 'translate-x-6' : 'translate-x-0'}`}
                                            />
                                        </button>
                                    </div>
                                </div>

                                {/* Content Area */}
                                <div className="p-6">
                                    {!advancedView ? (
                                        /* Simple View */
                                        <SimpleResultsView result={result} />
                                    ) : (
                                        /* Advanced View */
                                        <div className="space-y-6">
                                            {/* Compact Risk Summary */}
                                            <div className="flex items-center justify-between p-4 bg-slate-50 rounded-xl">
                                                <div className="flex items-center gap-3">
                                                    <span className={`text-2xl font-bold ${result.prediction === 1 ? 'text-red-600' : 'text-green-600'}`}>
                                                        {result.probability}% Risk
                                                    </span>
                                                    <span className={`px-2 py-1 text-xs font-semibold rounded-full ${result.prediction === 1 ? 'bg-red-100 text-red-700' : 'bg-green-100 text-green-700'}`}>
                                                        {result.prediction === 1 ? 'High Risk' : 'Low Risk'}
                                                    </span>
                                                </div>
                                                <span className="text-sm text-slate-500">Based on 17 health indicators</span>
                                            </div>

                                            {/* SHAP Waterfall Plot */}
                                            <div className="bg-white p-6 rounded-xl border border-slate-200">
                                                <div className="flex items-center gap-2 mb-4">
                                                    <Activity className="text-purple-600 w-5 h-5" />
                                                    <h4 className="font-bold text-slate-800">SHAP Waterfall Analysis</h4>
                                                    <span className="text-xs text-slate-400 ml-2">Per-patient feature contributions</span>
                                                </div>

                                                {/* Waterfall Visualization */}
                                                <div className="space-y-2">
                                                    {/* Base Value */}
                                                    <div className="flex items-center gap-2 py-2 border-b border-dashed border-slate-200">
                                                        <span className="w-32 text-xs font-medium text-slate-500">Base Value</span>
                                                        <div className="flex-1 flex items-center">
                                                            <div className="h-6 bg-slate-200 rounded" style={{ width: `${Math.min(50, Math.abs(result.shap_explanation?.base_value || 0) * 100)}%` }}></div>
                                                            <span className="ml-2 text-sm font-mono text-slate-600">{(result.shap_explanation?.base_value || 0).toFixed(3)}</span>
                                                        </div>
                                                    </div>

                                                    {/* Feature Contributions - Waterfall Style */}
                                                    {result.shap_values?.slice(0, 8).map((item, idx) => {
                                                        const isPositive = item.value > 0;
                                                        const absValue = Math.abs(item.value);
                                                        const barWidth = Math.min(80, absValue * 200);

                                                        return (
                                                            <div key={idx} className="flex items-center gap-2 py-1.5">
                                                                <span className="w-32 text-xs font-medium text-slate-600 truncate" title={item.name}>
                                                                    {item.name}
                                                                </span>
                                                                <div className="flex-1 flex items-center h-7">
                                                                    {/* Connector line from previous */}
                                                                    <div className="w-2 h-px bg-slate-300"></div>

                                                                    {/* Contribution bar */}
                                                                    <div
                                                                        className={`h-6 rounded flex items-center justify-end px-1 ${isPositive ? 'bg-red-400' : 'bg-emerald-400'}`}
                                                                        style={{ width: `${barWidth}%`, minWidth: '20px' }}
                                                                    >
                                                                        <span className="text-[10px] font-bold text-white">
                                                                            {isPositive ? '+' : ''}{item.value.toFixed(3)}
                                                                        </span>
                                                                    </div>

                                                                    {/* Arrow indicator */}
                                                                    <span className={`ml-1 text-xs ${isPositive ? 'text-red-500' : 'text-emerald-500'}`}>
                                                                        {isPositive ? '↑' : '↓'}
                                                                    </span>
                                                                </div>
                                                            </div>
                                                        );
                                                    })}

                                                    {/* Final Prediction */}
                                                    <div className="flex items-center gap-2 py-2 mt-2 border-t-2 border-slate-300 bg-slate-50 rounded px-2">
                                                        <span className="w-32 text-xs font-bold text-slate-700">Final Score</span>
                                                        <div className="flex-1 flex items-center">
                                                            <div
                                                                className={`h-7 rounded ${result.prediction === 1 ? 'bg-red-500' : 'bg-emerald-500'}`}
                                                                style={{ width: `${Math.min(90, result.probability)}%` }}
                                                            ></div>
                                                            <span className={`ml-2 text-sm font-bold ${result.prediction === 1 ? 'text-red-600' : 'text-emerald-600'}`}>
                                                                {result.probability}%
                                                            </span>
                                                        </div>
                                                    </div>
                                                </div>

                                                <div className="flex gap-4 mt-4 text-xs text-slate-500">
                                                    <span className="flex items-center gap-1"><span className="w-3 h-3 bg-red-400 rounded"></span> Increases Risk</span>
                                                    <span className="flex items-center gap-1"><span className="w-3 h-3 bg-emerald-400 rounded"></span> Decreases Risk</span>
                                                </div>
                                            </div>

                                            {/* LIME Text Rationale */}
                                            <div className="bg-white p-6 rounded-xl border border-slate-200">
                                                <div className="flex items-center gap-2 mb-4">
                                                    <FileText className="text-blue-600 w-5 h-5" />
                                                    <h4 className="font-bold text-slate-800">Clinical Rationale</h4>
                                                    <span className="text-xs text-slate-400 ml-2">LIME-based explanation</span>
                                                </div>

                                                <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                                                    {/* Risk Factors */}
                                                    <div className="bg-red-50 p-4 rounded-lg border border-red-100">
                                                        <h5 className="font-semibold text-red-700 mb-3 flex items-center gap-2">
                                                            <AlertCircle className="w-4 h-4" />
                                                            Risk-Increasing Factors
                                                        </h5>
                                                        <ul className="space-y-2">
                                                            {result.lime_explanation
                                                                ?.filter(item => item.weight > 0)
                                                                .slice(0, 4)
                                                                .map((item, idx) => (
                                                                    <li key={idx} className="flex items-start gap-2 text-sm text-red-800">
                                                                        <span className="text-red-500 mt-0.5">•</span>
                                                                        <span>{item.feature.replace(/[<>=]/g, ' ').trim()}</span>
                                                                    </li>
                                                                ))}
                                                            {(!result.lime_explanation?.some(i => i.weight > 0)) && (
                                                                <li className="text-sm text-slate-400 italic">No significant risk factors identified</li>
                                                            )}
                                                        </ul>
                                                    </div>

                                                    {/* Protective Factors */}
                                                    <div className="bg-emerald-50 p-4 rounded-lg border border-emerald-100">
                                                        <h5 className="font-semibold text-emerald-700 mb-3 flex items-center gap-2">
                                                            <CheckCircle className="w-4 h-4" />
                                                            Protective Factors
                                                        </h5>
                                                        <ul className="space-y-2">
                                                            {result.lime_explanation
                                                                ?.filter(item => item.weight < 0)
                                                                .slice(0, 4)
                                                                .map((item, idx) => (
                                                                    <li key={idx} className="flex items-start gap-2 text-sm text-emerald-800">
                                                                        <span className="text-emerald-500 mt-0.5">•</span>
                                                                        <span>{item.feature.replace(/[<>=]/g, ' ').trim()}</span>
                                                                    </li>
                                                                ))}
                                                            {(!result.lime_explanation?.some(i => i.weight < 0)) && (
                                                                <li className="text-sm text-slate-400 italic">No significant protective factors identified</li>
                                                            )}
                                                        </ul>
                                                    </div>
                                                </div>
                                            </div>

                                            {/* SHAP Beeswarm Model Overview */}
                                            <div className="bg-white p-6 rounded-xl border border-slate-200">
                                                <div className="flex items-center gap-2 mb-4">
                                                    <BarChart2 className="text-amber-600 w-5 h-5" />
                                                    <h4 className="font-bold text-slate-800">Model Overview (SHAP Beeswarm)</h4>
                                                    <span className="text-xs text-slate-400 ml-2">Feature importance across samples</span>
                                                </div>

                                                {loadingBeeswarm ? (
                                                    <div className="flex items-center justify-center py-8">
                                                        <div className="animate-spin rounded-full h-8 w-8 border-b-2 border-amber-500"></div>
                                                        <span className="ml-2 text-slate-500">Loading model overview...</span>
                                                    </div>
                                                ) : beeswarmData ? (
                                                    <div className="space-y-2">
                                                        {beeswarmData.summary?.slice(0, 10).map((feature, idx) => {
                                                            const maxShap = Math.max(...feature.points.map(p => Math.abs(p.shap)));
                                                            const scale = maxShap > 0 ? 80 / maxShap : 1;

                                                            return (
                                                                <div key={idx} className="flex items-center gap-2 py-1">
                                                                    <span className="w-36 text-xs font-medium text-slate-600 truncate" title={feature.feature}>
                                                                        {feature.feature}
                                                                    </span>
                                                                    <div className="flex-1 h-6 relative bg-slate-50 rounded overflow-hidden">
                                                                        {/* Center line */}
                                                                        <div className="absolute left-1/2 top-0 bottom-0 w-px bg-slate-300"></div>

                                                                        {/* Beeswarm dots */}
                                                                        {feature.points.map((point, pIdx) => {
                                                                            const xPos = 50 + (point.shap * scale);
                                                                            const yJitter = (pIdx % 5) * 4 + 3;
                                                                            const isPositive = point.shap > 0;
                                                                            const intensity = Math.min(1, Math.abs(point.value) / 10);

                                                                            return (
                                                                                <div
                                                                                    key={pIdx}
                                                                                    className="absolute w-2 h-2 rounded-full opacity-70"
                                                                                    style={{
                                                                                        left: `${Math.max(2, Math.min(98, xPos))}%`,
                                                                                        top: `${yJitter}px`,
                                                                                        backgroundColor: isPositive
                                                                                            ? `rgba(239, 68, 68, ${0.4 + intensity * 0.6})`
                                                                                            : `rgba(34, 197, 94, ${0.4 + intensity * 0.6})`
                                                                                    }}
                                                                                    title={`SHAP: ${point.shap.toFixed(3)}, Value: ${point.value.toFixed(2)}`}
                                                                                ></div>
                                                                            );
                                                                        })}
                                                                    </div>
                                                                    <span className="w-12 text-xs text-slate-500 text-right">
                                                                        {feature.mean_abs_shap.toFixed(3)}
                                                                    </span>
                                                                </div>
                                                            );
                                                        })}

                                                        <div className="flex justify-between mt-4 text-xs text-slate-500 px-36">
                                                            <span>← Lowers Risk</span>
                                                            <span>Raises Risk →</span>
                                                        </div>
                                                        <p className="text-xs text-slate-400 mt-2 text-center">
                                                            Each dot represents a sample. Position = SHAP impact. Color intensity = feature value.
                                                        </p>
                                                    </div>
                                                ) : (
                                                    <div className="text-center py-8 text-slate-400">
                                                        <p>Beeswarm data not available</p>
                                                    </div>
                                                )}
                                            </div>
                                        </div>
                                    )}
                                </div>
                            </div>

                            {/* Gemini AI Insights Card - Always visible */}
                            <div className="bg-[#EFF6FF] p-6 rounded-2xl border border-blue-100 shadow-sm relative overflow-hidden">
                                <div className="flex items-center justify-between mb-4">
                                    <div className="flex items-center gap-2">
                                        <Bot className="w-6 h-6 text-[#2563eb]" />
                                        <h4 className="font-bold text-slate-800 text-lg">AI Health Insights</h4>
                                    </div>
                                    {!aiInsight && (
                                        <button
                                            onClick={handleGenerateInsight}
                                            disabled={loadingInsight}
                                            className="flex items-center gap-2 bg-[#2563eb] hover:bg-blue-700 text-white px-4 py-2 rounded-lg text-sm font-semibold transition-all disabled:opacity-50 shadow-md shadow-blue-200"
                                        >
                                            {loadingInsight ? (
                                                <span className="flex items-center gap-2">Generating...</span>
                                            ) : (
                                                <>
                                                    <Sparkles className="w-4 h-4" /> Generate Insights
                                                </>
                                            )}
                                        </button>
                                    )}
                                </div>

                                {aiInsight && (
                                    <motion.div
                                        initial={{ opacity: 0, y: 10 }}
                                        animate={{ opacity: 1, y: 0 }}
                                        className="bg-white/80 p-4 rounded-xl border border-blue-100 text-slate-700 text-sm leading-relaxed shadow-sm"
                                    >
                                        <div className="prose prose-sm prose-blue max-w-none">
                                            {aiInsight.split('\n').map((line, i) => (
                                                line.trim() && <p key={i} className="mb-3 last:mb-0">{line}</p>
                                            ))}
                                        </div>
                                    </motion.div>
                                )}
                            </div>

                            {/* Advanced Analysis Panel */}
                            <AdvancedAnalysisPanel
                                uqData={uqResult}
                                fairnessData={fairnessResult}
                                xaiEvalData={xaiEvalResult}
                                loading={loadingAdvanced}
                                onAnalyze={handleAdvancedAnalysis}
                                hasResult={!!result}
                            />
                        </motion.div>
                    )}
                </AnimatePresence>
            </div>
        </div>
    );
};

// About Page Component
const AboutPage = () => (
    <div className="max-w-4xl mx-auto space-y-8">
        <div className="bg-white p-8 rounded-3xl border border-slate-100 shadow-sm">
            <h2 className="text-3xl font-bold text-slate-900 mb-6 text-center">About HeartXplain</h2>
            <div className="prose prose-slate prose-lg mx-auto">
                <p className="text-center">
                    HeartXplain is a final year project (Undergraduate Thesis) designed to bridge the gap between complex AI models and clinical interpretability.
                    Using a hybrid approach of machine learning and Explainable AI (XAI), we aim to provide doctors with not just a prediction, but a transparent reasoning process.
                </p>

                <h3 className="text-xl font-bold text-slate-800 mt-8 mb-4 text-center">The Stack</h3>
                <ul className="grid grid-cols-1 sm:grid-cols-2 gap-4 list-none pl-0">
                    <li className="flex items-center gap-2 p-3 bg-slate-50 rounded-lg">
                        <Database className="w-5 h-5 text-[#F87171]" /> <span>UCI Heart Disease Dataset</span>
                    </li>
                    <li className="flex items-center gap-2 p-3 bg-slate-50 rounded-lg">
                        <ShieldCheck className="w-5 h-5 text-green-500" /> <span>XGBoost Classifier</span>
                    </li>
                    <li className="flex items-center gap-2 p-3 bg-slate-50 rounded-lg">
                        <BarChart2 className="w-5 h-5 text-purple-500" /> <span>SHAP & LIME for XAI</span>
                    </li>
                    <li className="flex items-center gap-2 p-3 bg-slate-50 rounded-lg">
                        <Activity className="w-5 h-5 text-red-500" /> <span>React & FastAPI</span>
                    </li>
                </ul>

                <div className="mt-8 p-6 bg-[#FEE2E2] rounded-2xl border border-red-100">
                    <h3 className="text-red-900 font-bold mb-2">Developer Note</h3>
                    <p className="text-red-800 text-sm">
                        This project uses `sessionStorage` to persist your input data while you navigate between the About and Predictor pages.
                        No data is permanently stored on our servers.
                    </p>
                </div>

                <div className="mt-8">
                    <a href="#" className="inline-flex items-center gap-2 text-slate-600 hover:text-slate-900 transition-colors">
                        <svg className="w-6 h-6" fill="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                            <path fillRule="evenodd" d="M12 2C6.477 2 2 6.484 2 12.017c0 4.425 2.865 8.18 6.839 9.504.5.092.682-.217.682-.483 0-.237-.008-.868-.013-1.703-2.782.605-3.369-1.343-3.369-1.343-.454-1.158-1.11-1.466-1.11-1.466-.908-.62.069-.608.069-.608 1.003.07 1.531 1.032 1.531 1.032.892 1.53 2.341 1.088 2.91.832.092-.647.35-1.088.636-1.338-2.22-.253-4.555-1.113-4.555-4.951 0-1.093.39-1.988 1.029-2.688-.103-.253-.446-1.272.098-2.65 0 0 .84-.27 2.75 1.026A9.564 9.564 0 0112 6.844c.85.004 1.705.115 2.504.337 1.909-1.296 2.747-1.027 2.747-1.027.546 1.379.202 2.398.1 2.651.64.7 1.028 1.595 1.028 2.688 0 3.848-2.339 4.695-4.566 4.943.359.309.678.92.678 1.855 0 1.338-.012 2.419-.012 2.747 0 .268.18.58.688.482A10.019 10.019 0 0022 12.017C22 6.484 17.522 2 12 2z" clipRule="evenodd" />
                        </svg>
                        <span>Visit GitHub Repository</span>
                    </a>
                </div>
            </div>
        </div>
    </div>
);

const HomeIcon = (props) => (
    <svg {...props} xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round"><path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z" /><polyline points="9 22 9 12 15 12 15 22" /></svg>
);

// --- Main App Component ---

export default function App() {
    const [activePage, setActivePage] = useState('home');
    const [isSidebarOpen, setSidebarOpen] = useState(false);

    // Simplified Mobile State - Check locally for resizing only if strictly needed,
    // otherwise CSS handles most. But we keep listener for minor adjustments if needed.
    // However, for layout structure, we leverage Tailwind.

    const toggleSidebar = () => setSidebarOpen(!isSidebarOpen);

    return (
        <div className="min-h-screen bg-[#F8FAFC] font-['Poppins'] text-slate-900 selection:bg-red-100">
            <style>{`
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
        body { font-family: 'Poppins', sans-serif; }
      `}</style>

            {/* Sidebar handles its own responsive visibility via CSS classes */}
            <Sidebar
                activePage={activePage}
                setActivePage={setActivePage}
                isOpen={isSidebarOpen}
                toggleSidebar={toggleSidebar}
            />

            {/* Mobile Header - Visible only on small screens */}
            <div className="lg:hidden fixed top-0 left-0 right-0 h-16 bg-white border-b border-slate-200 z-30 flex items-center px-4 justify-between">
                <div className="flex items-center gap-2">
                    <Heart className="w-6 h-6 text-[#F87171]" fill="#F87171" />
                    <span className="font-bold text-slate-900">HeartXplain</span>
                </div>
                <button onClick={toggleSidebar} className="p-2 rounded-lg hover:bg-slate-100">
                    {isSidebarOpen ? <X /> : <Menu />}
                </button>
            </div>

            {/* Main Content Area */}
            {/* Added lg:ml-64 to push content when sidebar is static on desktop */}
            {/* Added pt-20 for mobile header clearance, adjusted for desktop */}
            <main className="transition-all duration-300 min-h-screen lg:ml-64 pt-20 p-4 lg:p-12 lg:pt-12">
                <AnimatePresence mode="wait">
                    {activePage === 'home' && (
                        <motion.div
                            key="home"
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -10 }}
                            transition={{ duration: 0.3 }}
                        >
                            <HomePage onNavigate={() => setActivePage('predictor')} />
                        </motion.div>
                    )}

                    {activePage === 'predictor' && (
                        <motion.div
                            key="predictor"
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -10 }}
                            transition={{ duration: 0.3 }}
                        >
                            <PredictorPage />
                        </motion.div>
                    )}

                    {activePage === 'about' && (
                        <motion.div
                            key="about"
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -10 }}
                            transition={{ duration: 0.3 }}
                        >
                            <AboutPage />
                        </motion.div>
                    )}
                </AnimatePresence>
            </main>

            {/* Restored the global Footer */}
            <footer className="py-6 text-center text-slate-400 text-sm lg:ml-64">
                © 2026 HeartXplain Project. All rights reserved.
            </footer>

            {/* Persistent Chatbot */}
            <Chatbot />
        </div>
    );
}