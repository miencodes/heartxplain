import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import {
    Shield,
    Users,
    BarChart3,
    TrendingUp,
    AlertTriangle,
    CheckCircle2,
    Info,
    Loader2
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
    Cell,
    RadarChart,
    PolarGrid,
    PolarAngleAxis,
    PolarRadiusAxis,
    Radar
} from 'recharts';

// Tab Button Component
const TabButton = ({ active, onClick, icon: Icon, label }) => (
    <button
        onClick={onClick}
        className={`flex items-center gap-2 px-4 py-3 rounded-xl font-medium transition-all text-sm whitespace-nowrap
            ${active
                ? 'bg-[#F87171] text-white shadow-lg shadow-red-200'
                : 'bg-slate-100 text-slate-600 hover:bg-slate-200'}`}
    >
        <Icon className="w-4 h-4" />
        {label}
    </button>
);

// Uncertainty Quantification Display
const UQDisplay = ({ data }) => {
    // Handle null, undefined, or error responses
    if (!data || data.detail) {
        return (
            <div className="text-center py-8">
                <p className="text-slate-500">Uncertainty data is not available.</p>
                {data?.detail && (
                    <p className="text-red-500 text-sm mt-2">Error: {data.detail}</p>
                )}
            </div>
        );
    }

    // Validate required fields exist and are numbers
    const probability = typeof data.probability === 'number' ? data.probability : null;
    const lowerBound = typeof data.lower_bound === 'number' ? data.lower_bound : null;
    const upperBound = typeof data.upper_bound === 'number' ? data.upper_bound : null;
    const confidenceLevel = typeof data.confidence_level === 'number' ? data.confidence_level : null;

    // If critical data is missing, show an error
    if (probability === null || lowerBound === null || upperBound === null) {
        return (
            <div className="text-center py-8">
                <p className="text-slate-500">Uncertainty data is incomplete.</p>
                <p className="text-sm text-slate-400 mt-2">Please run the analysis again.</p>
            </div>
        );
    }

    const intervalWidth = upperBound - lowerBound;

    return (
        <div className="space-y-6">
            <div className="text-center">
                <h4 className="text-lg font-bold text-slate-800 mb-2">Prediction Confidence</h4>
                <p className="text-sm text-slate-500">
                    {data.interpretation || 'Confidence interval for the prediction'}
                </p>
            </div>

            {/* Visual Range */}
            <div className="bg-slate-50 rounded-2xl p-6">
                <div className="flex justify-between text-sm text-slate-500 mb-2">
                    <span>Lower Bound</span>
                    <span>Upper Bound</span>
                </div>

                {/* Range Bar */}
                <div className="relative h-12 bg-gradient-to-r from-green-200 via-yellow-200 to-red-200 rounded-xl overflow-hidden">
                    {/* Confidence Interval Highlight */}
                    <div
                        className="absolute top-0 bottom-0 bg-blue-400/40 border-2 border-blue-500"
                        style={{
                            left: `${lowerBound}%`,
                            width: `${intervalWidth}%`
                        }}
                    />
                    {/* Current Prediction Marker */}
                    <div
                        className="absolute top-0 bottom-0 w-1 bg-slate-800"
                        style={{ left: `${probability}%` }}
                    >
                        <div className="absolute -top-6 left-1/2 -translate-x-1/2 bg-slate-800 text-white text-xs px-2 py-1 rounded whitespace-nowrap">
                            {probability.toFixed(1)}%
                        </div>
                    </div>
                </div>

                <div className="flex justify-between mt-2">
                    <span className="text-lg font-bold text-green-600">{lowerBound.toFixed(1)}%</span>
                    <span className="text-lg font-bold text-red-600">{upperBound.toFixed(1)}%</span>
                </div>
            </div>

            {/* Stats Grid */}
            <div className="grid grid-cols-3 gap-4">
                <div className="bg-white border border-slate-200 rounded-xl p-4 text-center">
                    <p className="text-2xl font-bold text-slate-800">{probability.toFixed(1)}%</p>
                    <p className="text-xs text-slate-500 mt-1">Point Estimate</p>
                </div>
                <div className="bg-white border border-slate-200 rounded-xl p-4 text-center">
                    <p className="text-2xl font-bold text-blue-600">{intervalWidth.toFixed(1)}%</p>
                    <p className="text-xs text-slate-500 mt-1">Interval Width</p>
                </div>
                <div className="bg-white border border-slate-200 rounded-xl p-4 text-center">
                    <p className="text-2xl font-bold text-purple-600">
                        {confidenceLevel !== null ? Math.round(confidenceLevel * 100) : 95}%
                    </p>
                    <p className="text-xs text-slate-500 mt-1">Confidence Level</p>
                </div>
            </div>
        </div>
    );
};

// Fairness Display
const FairnessDisplay = ({ data }) => {
    // Handle null, undefined, or error responses
    if (!data || data.detail) {
        return (
            <div className="text-center py-8">
                <p className="text-slate-500">Fairness data is not available.</p>
                {data?.detail && (
                    <p className="text-red-500 text-sm mt-2">Error: {data.detail}</p>
                )}
            </div>
        );
    }

    // Validate required nested structures
    if (!data.overall || !data.sex || !data.age_group || !data.interpretation) {
        return (
            <div className="text-center py-8">
                <p className="text-slate-500">Fairness data is incomplete.</p>
                <p className="text-sm text-slate-400 mt-2">Please run the analysis again.</p>
            </div>
        );
    }


    // Prepare chart data
    const chartData = [
        {
            name: 'Sex (M vs F)',
            'Demographic Parity': data.sex.demographic_parity_difference,
            'Equalized Odds': data.sex.equalized_odds_difference
        },
        {
            name: 'Age (<50 vs ≥50)',
            'Demographic Parity': data.age_group.demographic_parity_difference,
            'Equalized Odds': data.age_group.equalized_odds_difference
        }
    ];

    const getStatusColor = (value) => {
        if (value < 0.1) return 'text-green-600';
        if (value < 0.2) return 'text-yellow-600';
        return 'text-red-600';
    };

    const getStatusIcon = (value) => {
        if (value < 0.1) return <CheckCircle2 className="w-4 h-4 text-green-600" />;
        if (value < 0.2) return <AlertTriangle className="w-4 h-4 text-yellow-600" />;
        return <AlertTriangle className="w-4 h-4 text-red-600" />;
    };

    return (
        <div className="space-y-6">
            {/* Overall Stats */}
            <div className="grid grid-cols-2 gap-4">
                <div className="bg-blue-50 border border-blue-100 rounded-xl p-4">
                    <p className="text-sm text-blue-600 font-medium">Model Accuracy</p>
                    <p className="text-2xl font-bold text-blue-800">{(data.overall.accuracy * 100).toFixed(1)}%</p>
                </div>
                <div className="bg-purple-50 border border-purple-100 rounded-xl p-4">
                    <p className="text-sm text-purple-600 font-medium">Total Samples</p>
                    <p className="text-2xl font-bold text-purple-800">{data.overall.total_samples}</p>
                </div>
            </div>

            {/* Fairness Metrics Table */}
            <div className="bg-white border border-slate-200 rounded-xl overflow-hidden">
                <table className="w-full text-sm">
                    <thead className="bg-slate-50">
                        <tr>
                            <th className="text-left px-4 py-3 font-semibold text-slate-700">Attribute</th>
                            <th className="text-center px-4 py-3 font-semibold text-slate-700">Demographic Parity</th>
                            <th className="text-center px-4 py-3 font-semibold text-slate-700">Equalized Odds</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr className="border-t border-slate-100">
                            <td className="px-4 py-3 font-medium text-slate-800">Sex (Male vs Female)</td>
                            <td className="px-4 py-3 text-center">
                                <div className="flex items-center justify-center gap-2">
                                    {getStatusIcon(data.sex.demographic_parity_difference)}
                                    <span className={getStatusColor(data.sex.demographic_parity_difference)}>
                                        {(data.sex.demographic_parity_difference * 100).toFixed(1)}%
                                    </span>
                                </div>
                            </td>
                            <td className="px-4 py-3 text-center">
                                <div className="flex items-center justify-center gap-2">
                                    {getStatusIcon(data.sex.equalized_odds_difference)}
                                    <span className={getStatusColor(data.sex.equalized_odds_difference)}>
                                        {(data.sex.equalized_odds_difference * 100).toFixed(1)}%
                                    </span>
                                </div>
                            </td>
                        </tr>
                        <tr className="border-t border-slate-100">
                            <td className="px-4 py-3 font-medium text-slate-800">Age (&lt;50 vs ≥50)</td>
                            <td className="px-4 py-3 text-center">
                                <div className="flex items-center justify-center gap-2">
                                    {getStatusIcon(data.age_group.demographic_parity_difference)}
                                    <span className={getStatusColor(data.age_group.demographic_parity_difference)}>
                                        {(data.age_group.demographic_parity_difference * 100).toFixed(1)}%
                                    </span>
                                </div>
                            </td>
                            <td className="px-4 py-3 text-center">
                                <div className="flex items-center justify-center gap-2">
                                    {getStatusIcon(data.age_group.equalized_odds_difference)}
                                    <span className={getStatusColor(data.age_group.equalized_odds_difference)}>
                                        {(data.age_group.equalized_odds_difference * 100).toFixed(1)}%
                                    </span>
                                </div>
                            </td>
                        </tr>
                    </tbody>
                </table>
            </div>

            {/* Chart */}
            <div className="bg-white border border-slate-200 rounded-xl p-4">
                <h5 className="text-sm font-semibold text-slate-700 mb-4">Fairness Comparison</h5>
                <div className="h-48">
                    <ResponsiveContainer width="100%" height="100%">
                        <BarChart data={chartData} layout="vertical">
                            <CartesianGrid strokeDasharray="3 3" horizontal={false} />
                            <XAxis type="number" domain={[0, 0.5]} tickFormatter={(v) => `${(v * 100).toFixed(0)}%`} />
                            <YAxis dataKey="name" type="category" width={100} tick={{ fontSize: 12 }} />
                            <Tooltip formatter={(v) => `${(v * 100).toFixed(2)}%`} />
                            <Legend />
                            <Bar dataKey="Demographic Parity" fill="#3B82F6" radius={[0, 4, 4, 0]} />
                            <Bar dataKey="Equalized Odds" fill="#8B5CF6" radius={[0, 4, 4, 0]} />
                        </BarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Legend */}
            <div className="bg-slate-50 rounded-xl p-4 text-xs text-slate-600">
                <div className="flex items-start gap-2">
                    <Info className="w-4 h-4 text-slate-400 flex-shrink-0 mt-0.5" />
                    <div>
                        <p><strong>Demographic Parity:</strong> {data.interpretation.demographic_parity}</p>
                        <p className="mt-1"><strong>Equalized Odds:</strong> {data.interpretation.equalized_odds}</p>
                    </div>
                </div>
            </div>
        </div>
    );
};

// XAI Evaluation Display
const XAIEvalDisplay = ({ data }) => {
    // Handle null, undefined, or error responses
    if (!data || !data.shap || !data.lime) {
        return (
            <div className="text-center py-8">
                <p className="text-slate-500">XAI evaluation data is not available.</p>
                {data?.detail && (
                    <p className="text-red-500 text-sm mt-2">Error: {data.detail}</p>
                )}
            </div>
        );
    }

    const radarData = [
        { metric: 'SHAP Fidelity', value: data.shap.fidelity || 0 },
        { metric: 'SHAP Stability', value: data.shap.stability || 0 },
        { metric: 'LIME Stability', value: data.lime.stability || 0 },
        { metric: 'LIME Fidelity', value: data.lime.fidelity || 0 },
    ];

    const getScoreColor = (score) => {
        if (score >= 0.8) return 'text-green-600';
        if (score >= 0.6) return 'text-yellow-600';
        return 'text-red-600';
    };

    const getScoreBg = (score) => {
        if (score >= 0.8) return 'bg-green-50 border-green-200';
        if (score >= 0.6) return 'bg-yellow-50 border-yellow-200';
        return 'bg-red-50 border-red-200';
    };

    return (
        <div className="space-y-6">
            {/* Score Cards */}
            <div className="grid grid-cols-2 gap-4">
                {/* SHAP Card */}
                <div className={`rounded-xl p-4 border ${getScoreBg(data.shap.overall_score)}`}>
                    <div className="flex items-center gap-2 mb-3">
                        <div className="w-8 h-8 rounded-lg bg-purple-500 flex items-center justify-center">
                            <BarChart3 className="w-4 h-4 text-white" />
                        </div>
                        <span className="font-bold text-slate-800">SHAP</span>
                    </div>
                    <div className="space-y-2">
                        <div className="flex justify-between">
                            <span className="text-sm text-slate-600">Fidelity</span>
                            <span className={`font-semibold ${getScoreColor(data.shap.fidelity)}`}>
                                {(data.shap.fidelity * 100).toFixed(1)}%
                            </span>
                        </div>
                        <div className="flex justify-between">
                            <span className="text-sm text-slate-600">Stability</span>
                            <span className={`font-semibold ${getScoreColor(data.shap.stability)}`}>
                                {(data.shap.stability * 100).toFixed(1)}%
                            </span>
                        </div>
                        <div className="pt-2 border-t border-slate-200">
                            <div className="flex justify-between">
                                <span className="text-sm font-medium text-slate-700">Overall</span>
                                <span className={`font-bold text-lg ${getScoreColor(data.shap.overall_score)}`}>
                                    {(data.shap.overall_score * 100).toFixed(1)}%
                                </span>
                            </div>
                        </div>
                    </div>
                </div>

                {/* LIME Card */}
                <div className={`rounded-xl p-4 border ${getScoreBg(data.lime.overall_score)}`}>
                    <div className="flex items-center gap-2 mb-3">
                        <div className="w-8 h-8 rounded-lg bg-emerald-500 flex items-center justify-center">
                            <TrendingUp className="w-4 h-4 text-white" />
                        </div>
                        <span className="font-bold text-slate-800">LIME</span>
                    </div>
                    <div className="space-y-2">
                        <div className="flex justify-between">
                            <span className="text-sm text-slate-600">Fidelity</span>
                            <span className={`font-semibold ${getScoreColor(data.lime.fidelity)}`}>
                                {(data.lime.fidelity * 100).toFixed(1)}%
                            </span>
                        </div>
                        <div className="flex justify-between">
                            <span className="text-sm text-slate-600">Stability</span>
                            <span className={`font-semibold ${getScoreColor(data.lime.stability)}`}>
                                {(data.lime.stability * 100).toFixed(1)}%
                            </span>
                        </div>
                        <div className="pt-2 border-t border-slate-200">
                            <div className="flex justify-between">
                                <span className="text-sm font-medium text-slate-700">Overall</span>
                                <span className={`font-bold text-lg ${getScoreColor(data.lime.overall_score)}`}>
                                    {(data.lime.overall_score * 100).toFixed(1)}%
                                </span>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            {/* Radar Chart */}
            <div className="bg-white border border-slate-200 rounded-xl p-4">
                <h5 className="text-sm font-semibold text-slate-700 mb-4 text-center">XAI Quality Overview</h5>
                <div className="h-64">
                    <ResponsiveContainer width="100%" height="100%">
                        <RadarChart data={radarData}>
                            <PolarGrid />
                            <PolarAngleAxis dataKey="metric" tick={{ fontSize: 11 }} />
                            <PolarRadiusAxis domain={[0, 1]} tick={{ fontSize: 10 }} />
                            <Radar
                                name="Score"
                                dataKey="value"
                                stroke="#F87171"
                                fill="#F87171"
                                fillOpacity={0.4}
                            />
                        </RadarChart>
                    </ResponsiveContainer>
                </div>
            </div>

            {/* Interpretation */}
            <div className="bg-slate-50 rounded-xl p-4 text-xs text-slate-600">
                <div className="flex items-start gap-2">
                    <Info className="w-4 h-4 text-slate-400 flex-shrink-0 mt-0.5" />
                    <div>
                        <p><strong>Fidelity:</strong> {data.interpretation.fidelity}</p>
                        <p className="mt-1"><strong>Stability:</strong> {data.interpretation.stability}</p>
                    </div>
                </div>
            </div>
        </div>
    );
};

// Main Advanced Analysis Panel
const AdvancedAnalysisPanel = ({
    uqData,
    fairnessData,
    xaiEvalData,
    loading,
    onAnalyze,
    hasResult
}) => {
    const [activeTab, setActiveTab] = React.useState('uq');

    const hasData = uqData || fairnessData || xaiEvalData;

    return (
        <motion.div
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            className="bg-white rounded-2xl border border-slate-200 shadow-sm overflow-hidden"
        >
            {/* Header */}
            <div className="p-6 border-b border-slate-100 bg-gradient-to-r from-slate-50 to-white">
                <div className="flex items-center justify-between flex-wrap gap-4">
                    <div className="flex items-center gap-3">
                        <div className="w-10 h-10 rounded-xl bg-gradient-to-br from-[#F87171] to-[#DC2626] flex items-center justify-center">
                            <Shield className="w-5 h-5 text-white" />
                        </div>
                        <div>
                            <h3 className="text-lg font-bold text-slate-800">Advanced Analysis</h3>
                            <p className="text-xs text-slate-500">UQ, Fairness & XAI Evaluation</p>
                        </div>
                    </div>

                    {!hasData && hasResult && (
                        <button
                            onClick={onAnalyze}
                            disabled={loading}
                            className="flex items-center gap-2 bg-[#F87171] hover:bg-[#DC2626] text-white px-5 py-2.5 rounded-xl font-medium transition-all disabled:opacity-50 shadow-lg shadow-red-200"
                        >
                            {loading ? (
                                <>
                                    <Loader2 className="w-4 h-4 animate-spin" />
                                    Analyzing...
                                </>
                            ) : (
                                <>
                                    <TrendingUp className="w-4 h-4" />
                                    Run Analysis
                                </>
                            )}
                        </button>
                    )}
                </div>
            </div>

            {/* Content */}
            {hasData ? (
                <div className="p-6">
                    {/* Tabs */}
                    <div className="flex gap-2 mb-6 overflow-x-auto pb-2">
                        <TabButton
                            active={activeTab === 'uq'}
                            onClick={() => setActiveTab('uq')}
                            icon={Shield}
                            label="Uncertainty"
                        />
                        <TabButton
                            active={activeTab === 'fairness'}
                            onClick={() => setActiveTab('fairness')}
                            icon={Users}
                            label="Fairness"
                        />
                        <TabButton
                            active={activeTab === 'xai'}
                            onClick={() => setActiveTab('xai')}
                            icon={BarChart3}
                            label="XAI Quality"
                        />
                    </div>

                    {/* Tab Content */}
                    <AnimatePresence mode="wait">
                        <motion.div
                            key={activeTab}
                            initial={{ opacity: 0, y: 10 }}
                            animate={{ opacity: 1, y: 0 }}
                            exit={{ opacity: 0, y: -10 }}
                            transition={{ duration: 0.2 }}
                        >
                            {activeTab === 'uq' && <UQDisplay data={uqData} />}
                            {activeTab === 'fairness' && <FairnessDisplay data={fairnessData} />}
                            {activeTab === 'xai' && <XAIEvalDisplay data={xaiEvalData} />}
                        </motion.div>
                    </AnimatePresence>
                </div>
            ) : (
                <div className="p-12 text-center">
                    {loading ? (
                        <div className="flex flex-col items-center gap-4">
                            <Loader2 className="w-10 h-10 text-[#F87171] animate-spin" />
                            <p className="text-slate-500">Running advanced analysis...</p>
                        </div>
                    ) : (
                        <div className="flex flex-col items-center gap-4">
                            <div className="w-16 h-16 rounded-2xl bg-slate-100 flex items-center justify-center">
                                <Shield className="w-8 h-8 text-slate-400" />
                            </div>
                            <div>
                                <p className="text-slate-600 font-medium">Advanced Analysis Available</p>
                                <p className="text-sm text-slate-400 mt-1">
                                    Click "Run Analysis" to compute uncertainty, fairness, and XAI metrics
                                </p>
                            </div>
                        </div>
                    )}
                </div>
            )}
        </motion.div>
    );
};

export default AdvancedAnalysisPanel;
